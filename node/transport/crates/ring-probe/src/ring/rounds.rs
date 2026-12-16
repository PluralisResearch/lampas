//! The rounds each role runs: the head starts them, at most `window` in flight, and reads each back from the tail; a
//! body or the tail forwards each once its lead frame comes, the tail as a plan frame when the closing hop carries one.

use std::collections::VecDeque;

use pluralis_transport::{Inbound, Outbound, PRODUCTION, Priority};
use tokio::time::{Instant, sleep_until};

use super::{Arrival, Marker, Probe};
use crate::frames::END;
use crate::links::after;
use crate::{Fault, Options, Pace, Role};

/// The rounds the head keeps in flight under `pace`: one under a round time, as a ring serving one session runs,
/// and under bulk the smallest window of the streams a round of `options` uses, so each link's receiver can hold every
/// frame in flight and no hop's send waits on the head while the head waits for a round back.
pub(super) fn window(options: &Options) -> usize {
    match options.pace {
        Pace::Rounds(_) => 1,
        Pace::Bulk => options
            .round
            .frames()
            .map(|(priority, _size)| match priority {
                Priority::Decode => PRODUCTION.decode_window.value,
                Priority::Prefill => PRODUCTION.prefill_window.value,
            })
            .min()
            // invariant: a round has a frame and the windows are small production values, so neither fallback is
            // taken
            .map_or(1, |frames| usize::try_from(frames).unwrap_or(1)),
    }
}

impl Probe {
    /// The head's rounds for the run's seconds, at most `window` in flight, then the end marker once every round is
    /// back; whether the marker came back.
    pub(super) async fn lead(
        &mut self,
        outbound: &Outbound,
        inbound: &Inbound,
    ) -> Result<bool, Fault> {
        let end = after(Instant::now(), self.options.seconds);
        let mut flight: VecDeque<(u64, Instant)> = VecDeque::new();
        let mut start = Instant::now();
        let mut round = 0_u64;
        while start < end {
            if !self.send_round(outbound, round).await? {
                return Ok(false);
            }
            flight.push_back((round, start));
            while flight.len() >= self.window {
                let Some(oldest) = flight.pop_front() else {
                    break;
                };
                if !self.came_back(outbound, inbound, oldest).await? {
                    return Ok(false);
                }
            }
            round = round.saturating_add(1);
            self.spanned().await?;
            self.counted(outbound, inbound).await?;
            if let Pace::Rounds(gap) = self.options.pace {
                sleep_until(after(start, gap)).await;
            }
            start = Instant::now();
        }
        while let Some(oldest) = flight.pop_front() {
            if !self.came_back(outbound, inbound, oldest).await? {
                return Ok(false);
            }
        }
        let (priority, size) = self.options.round.lead();
        if !self.send(outbound, priority, size, END).await? {
            return Ok(false);
        }
        self.marker = Marker::Sent;
        self.back(outbound, inbound, END).await
    }

    /// Wait for the round `round`, started at `start`, to come back, and time its round trip; whether it came.
    pub(super) async fn came_back(
        &mut self,
        outbound: &Outbound,
        inbound: &Inbound,
        (round, start): (u64, Instant),
    ) -> Result<bool, Fault> {
        if !self.back(outbound, inbound, round).await? {
            return Ok(false);
        }
        self.trips.push(start.elapsed().as_secs_f64() * 1e3);
        self.rounds = self.rounds.saturating_add(1);
        Ok(true)
    }

    /// Wait for round `round` to come back to the head whole, every frame of it the head's inbound link carries (its
    /// plan frame, or the round's own frames when the closing hop carries them), or for the end marker; whether it
    /// came, since a closed or stalled link or a broken frame ends the head's rounds. A round counted back on its lead
    /// frame alone would let a load's chunks, which each hop forwards on the round's lead frame, pile up behind the
    /// rounds on a closing hop that carries them, until every link's prefill buffers were full and every probe waited
    /// on its successor's credit with none reading.
    pub(super) async fn back(
        &mut self,
        outbound: &Outbound,
        inbound: &Inbound,
        round: u64,
    ) -> Result<bool, Fault> {
        let until = after(Instant::now(), self.stall);
        while !self.whole(round) {
            match self.arrival(inbound, until, Some(outbound)).await? {
                Some(Arrival::Frame(..)) => {}
                Some(Arrival::Broken) | None => return Ok(false),
            }
        }
        Ok(true)
    }

    /// Whether round `round` has come back whole: the end marker once it came, and any other round once each priority
    /// the head's inbound link carries has passed it, since `arrival` takes each priority's frames in round order.
    fn whole(&self, round: u64) -> bool {
        if round == END {
            return self.marker == Marker::Came;
        }
        [Priority::Decode, Priority::Prefill]
            .into_iter()
            .filter(|&priority| self.expected(priority).is_some())
            .all(|priority| {
                self.next
                    .get(usize::from(priority == Priority::Prefill))
                    .is_some_and(|&next| next > round)
            })
    }

    /// A body's or the tail's frames: each round forwarded as the role does once its lead frame comes, until the end
    /// marker has been passed on; whether it was. The head's rounds are at most `most_rounds`, so the loop ends.
    pub(super) async fn relay(
        &mut self,
        outbound: &Outbound,
        inbound: &Inbound,
    ) -> Result<bool, Fault> {
        let (lead, lead_size) = self.options.round.lead();
        loop {
            self.counted(outbound, inbound).await?;
            let until = after(Instant::now(), self.stall);
            let Some(arrival) = self.arrival(inbound, until, Some(outbound)).await? else {
                return Ok(false);
            };
            // why: a broken frame means its round is lost, and a ring serving one session never sends it again
            let Arrival::Frame(priority, round) = arrival else {
                return Ok(false);
            };
            if priority == lead {
                let forwarded = match (self.role, self.options.plan, round) {
                    (Role::Tail, Some(plan), _) => {
                        self.send(outbound, Priority::Decode, plan, round).await?
                    }
                    (Role::Body | Role::Tail | Role::Head, _, END) => {
                        self.send(outbound, lead, lead_size, END).await?
                    }
                    (Role::Body | Role::Tail | Role::Head, _, _) => {
                        self.send_round(outbound, round).await?
                    }
                };
                if !forwarded {
                    return Ok(false);
                }
                if round == END {
                    return Ok(true);
                }
            }
        }
    }

    /// Send the round's frames of `round`, decode first; whether each was submitted.
    pub(super) async fn send_round(
        &mut self,
        outbound: &Outbound,
        round: u64,
    ) -> Result<bool, Fault> {
        for (priority, size) in self.options.round.frames() {
            if !self.send(outbound, priority, size, round).await? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
