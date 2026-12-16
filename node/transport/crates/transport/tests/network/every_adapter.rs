//! The buffer-lifetime cases every adapter passes, the decode priority, and the dialler's name on an accepted link.

use pluralis_frame::PREFIX_LEN;
use pluralis_transport::memory::{MemoryEndpoint, MemoryNetwork};
use pluralis_transport::{
    CloseReason, Error, Inbound, LinkState, PRODUCTION, Priority, TransportConfig, TransportPort,
};

use crate::support::{
    Adapter, Link, PATIENCE, QUIET, case, frame, link, on_every_adapter, send, small_windows,
    within,
};

/// A frame held by the receiver keeps its bytes while later frames pass through the same pool.
async fn a_held_frame_keeps_its_bytes(adapter: Adapter) {
    let Link {
        outbound,
        inbound,
        _endpoints,
        ..
    } = link(adapter, small_windows(2, 2)).await;
    let first = frame(4096, 0xA1);
    within(send(&outbound, Priority::Decode, &first).await.written())
        .await
        .unwrap();
    let held = within(inbound.receive()).await.unwrap();
    for fill in 0xB0..0xB8 {
        let next = frame(4096, fill);
        within(send(&outbound, Priority::Decode, &next).await.written())
            .await
            .unwrap();
        let passing = within(inbound.receive()).await.unwrap();
        assert_eq!(passing.bytes(), next.as_slice());
    }
    assert_eq!(held.bytes(), first.as_slice());
    assert_eq!(held.incarnation(), inbound.incarnation());
}

on_every_adapter!(a_held_frame_keeps_its_bytes =>
    lifetime_1__a_held_frame_keeps_its_bytes_on_memory: Adapter::Memory,
    lifetime_1__a_held_frame_keeps_its_bytes_on_tcp: Adapter::Tcp,
    lifetime_1__a_held_frame_keeps_its_bytes_on_tls: Adapter::Tls,
    lifetime_1__a_held_frame_keeps_its_bytes_on_quic: Adapter::Quic,
);

/// With every credit held by unconsumed frames the sender stalls at its egress owner; one consumed frame lets exactly
/// one more through.
async fn held_frames_stall_the_sender_until_one_is_consumed(adapter: Adapter) {
    let Link {
        outbound,
        inbound,
        _endpoints,
        ..
    } = link(adapter, small_windows(2, 2)).await;
    let tickets = [
        send(&outbound, Priority::Decode, &frame(64, 1)).await,
        send(&outbound, Priority::Decode, &frame(64, 2)).await,
    ];
    let first = within(inbound.receive()).await.unwrap();
    let second = within(inbound.receive()).await.unwrap();
    for mut ticket in tickets {
        within(ticket.written()).await.unwrap();
    }
    let mut third = send(&outbound, Priority::Decode, &frame(64, 3)).await;
    assert!(
        tokio::time::timeout(QUIET, inbound.receive())
            .await
            .is_err()
    );
    let credit = outbound.credit(Priority::Decode);
    assert_eq!((credit.limit, credit.sent, credit.queued), (2, 2, 1));
    drop(first);
    let arrived = within(inbound.receive()).await.unwrap();
    assert_eq!(arrived.bytes(), frame(64, 3).as_slice());
    within(third.written()).await.unwrap();
    assert!(
        tokio::time::timeout(QUIET, inbound.receive())
            .await
            .is_err()
    );
    assert_eq!(second.bytes(), frame(64, 2).as_slice());
}

on_every_adapter!(held_frames_stall_the_sender_until_one_is_consumed =>
    lifetime_2__held_frames_stall_the_sender_until_one_is_consumed_on_memory: Adapter::Memory,
    lifetime_2__held_frames_stall_the_sender_until_one_is_consumed_on_tcp: Adapter::Tcp,
    lifetime_2__held_frames_stall_the_sender_until_one_is_consumed_on_tls: Adapter::Tls,
    lifetime_2__held_frames_stall_the_sender_until_one_is_consumed_on_quic: Adapter::Quic,
);

/// A send buffer becomes reusable only once its bytes are written. With one buffer in the pool, the
/// next acquire gets it back only after the frame left it, so refilling it at once does not change
/// the frame that arrives. A resolved ticket means the buffer is back.
async fn a_buffer_is_reusable_only_after_its_bytes_are_written(adapter: Adapter) {
    let config = TransportConfig {
        memory_pipe_bytes: pluralis_transport::config::Sourced {
            value: 1024,
            source: "the case",
        },
        ..small_windows(1, 1)
    };
    let Link {
        outbound,
        inbound,
        _endpoints,
        ..
    } = link(adapter, config).await;
    let large = frame(1 << 20, 0x5A);
    let mut ticket = send(&outbound, Priority::Decode, &large).await;
    let mut reused = within(outbound.acquire_buffer(Priority::Decode, large.len()))
        .await
        .unwrap();
    reused.bytes_mut().fill(0xC3);
    let received = within(inbound.receive()).await.unwrap();
    assert!(
        received
            .bytes()
            .iter()
            .skip(PREFIX_LEN)
            .all(|byte| *byte == 0x5A)
    );
    assert_eq!(received.bytes(), large.as_slice());
    within(ticket.written()).await.unwrap();
    drop((reused, received));
    let mut second = send(&outbound, Priority::Decode, &frame(64, 0x01)).await;
    within(second.written()).await.unwrap();
    assert_eq!(outbound.credit(Priority::Decode).buffers_out, 0);
}

on_every_adapter!(a_buffer_is_reusable_only_after_its_bytes_are_written =>
    lifetime_3__a_buffer_is_reusable_only_after_its_bytes_are_written_on_memory: Adapter::Memory,
    lifetime_3__a_buffer_is_reusable_only_after_its_bytes_are_written_on_tcp: Adapter::Tcp,
    lifetime_3__a_buffer_is_reusable_only_after_its_bytes_are_written_on_tls: Adapter::Tls,
    lifetime_3__a_buffer_is_reusable_only_after_its_bytes_are_written_on_quic: Adapter::Quic,
);

/// Cancelling a frame that waits for credit returns its buffer. It takes no credit, and the
/// receiver never sees it.
async fn a_frame_waiting_for_credit_cancels_and_never_arrives(adapter: Adapter) {
    let Link {
        outbound,
        inbound,
        _endpoints,
        ..
    } = link(adapter, small_windows(1, 1)).await;
    within(
        send(&outbound, Priority::Decode, &frame(64, 1))
            .await
            .written(),
    )
    .await
    .unwrap();
    let held = within(inbound.receive()).await.unwrap();
    let mut doomed = send(&outbound, Priority::Decode, &frame(64, 2)).await;
    assert_eq!(outbound.credit(Priority::Decode).buffers_out, 1);
    assert!(outbound.cancel(doomed.id()).unwrap());
    assert_eq!(within(doomed.written()).await, Err(Error::Cancelled));
    let credit = outbound.credit(Priority::Decode);
    assert_eq!((credit.sent, credit.queued, credit.buffers_out), (1, 0, 0));
    drop(held);
    assert!(
        tokio::time::timeout(QUIET, inbound.receive())
            .await
            .is_err()
    );
    within(
        send(&outbound, Priority::Decode, &frame(64, 3))
            .await
            .written(),
    )
    .await
    .unwrap();
    assert_eq!(
        within(inbound.receive()).await.unwrap().bytes(),
        frame(64, 3).as_slice()
    );
}

on_every_adapter!(a_frame_waiting_for_credit_cancels_and_never_arrives =>
    lifetime_4__a_frame_waiting_for_credit_cancels_and_never_arrives_on_memory: Adapter::Memory,
    lifetime_4__a_frame_waiting_for_credit_cancels_and_never_arrives_on_tcp: Adapter::Tcp,
    lifetime_4__a_frame_waiting_for_credit_cancels_and_never_arrives_on_tls: Adapter::Tls,
    lifetime_4__a_frame_waiting_for_credit_cancels_and_never_arrives_on_quic: Adapter::Quic,
);

/// A buffer or a ticket of one link incarnation is refused by another link.
async fn another_incarnations_buffer_and_ticket_are_refused(adapter: Adapter) {
    let first = link(adapter, small_windows(2, 2)).await;
    let second = link(adapter, small_windows(2, 2)).await;
    let mut stale = within(first.outbound.acquire_buffer(Priority::Decode, 46))
        .await
        .unwrap();
    stale.bytes_mut().copy_from_slice(&frame(0, 7));
    let refused = second.outbound.send(stale);
    assert!(
        matches!(refused, Err(Error::StaleIncarnation { .. })),
        "{refused:?}"
    );
    assert_eq!(first.outbound.credit(Priority::Decode).buffers_out, 0);
    let ticket = send(&first.outbound, Priority::Decode, &frame(0, 8)).await;
    let refused = second.outbound.cancel(ticket.id());
    assert!(
        matches!(refused, Err(Error::StaleIncarnation { .. })),
        "{refused:?}"
    );
    assert_ne!(first.outbound.incarnation(), second.outbound.incarnation());
}

on_every_adapter!(another_incarnations_buffer_and_ticket_are_refused =>
    lifetime_5__another_incarnations_buffer_and_ticket_are_refused_on_memory: Adapter::Memory,
    lifetime_5__another_incarnations_buffer_and_ticket_are_refused_on_tcp: Adapter::Tcp,
    lifetime_5__another_incarnations_buffer_and_ticket_are_refused_on_tls: Adapter::Tls,
    lifetime_5__another_incarnations_buffer_and_ticket_are_refused_on_quic: Adapter::Quic,
);

/// Closing the receiving side ends the sender's waits with a named error and returns every buffer; frames the caller
/// holds stay valid.
async fn closing_either_side_ends_every_wait_and_returns_every_buffer(adapter: Adapter) {
    let Link {
        outbound,
        inbound,
        _endpoints,
        ..
    } = link(adapter, small_windows(1, 1)).await;
    within(
        send(&outbound, Priority::Decode, &frame(64, 1))
            .await
            .written(),
    )
    .await
    .unwrap();
    let held = within(inbound.receive()).await.unwrap();
    let mut stuck = send(&outbound, Priority::Decode, &frame(64, 2)).await;
    let mut events = outbound.events();
    within(inbound.close()).await;
    let ended = within(stuck.written()).await;
    assert!(
        matches!(
            ended,
            Err(Error::Closed(CloseReason::Peer | CloseReason::Io { .. }))
        ),
        "{ended:?}"
    );
    within(events.wait_for(|state| matches!(state, LinkState::Closed(_))))
        .await
        .unwrap();
    let refused = within(outbound.acquire_buffer(Priority::Decode, 64)).await;
    assert!(matches!(refused, Err(Error::Closed(_))), "{refused:?}");
    assert_eq!(outbound.credit(Priority::Decode).buffers_out, 0);
    assert_eq!(held.bytes(), frame(64, 1).as_slice());
    assert_eq!(inbound.buffers_out(Priority::Decode), 1);
    drop(held);
    assert_eq!(inbound.buffers_out(Priority::Decode), 0);
    within(outbound.close()).await;
    assert!(matches!(
        within(inbound.receive()).await,
        Err(Error::Closed(_))
    ));
}

on_every_adapter!(closing_either_side_ends_every_wait_and_returns_every_buffer =>
    lifetime_6__closing_either_side_ends_every_wait_and_returns_every_buffer_on_memory: Adapter::Memory,
    lifetime_6__closing_either_side_ends_every_wait_and_returns_every_buffer_on_tcp: Adapter::Tcp,
    lifetime_6__closing_either_side_ends_every_wait_and_returns_every_buffer_on_tls: Adapter::Tls,
    lifetime_6__closing_either_side_ends_every_wait_and_returns_every_buffer_on_quic: Adapter::Quic,
);

/// Close a link from its sending side while the receiver holds one frame of a decode window of
/// `window`. The receiver reads the close as the peer's, by name, and the held frame keeps its
/// bytes.
async fn the_senders_close_reads_as_the_peers_close(adapter: Adapter, window: u32) {
    let Link {
        outbound,
        inbound,
        _endpoints,
        ..
    } = link(adapter, small_windows(window, 1)).await;
    within(
        send(&outbound, Priority::Decode, &frame(64, 0x21))
            .await
            .written(),
    )
    .await
    .unwrap();
    let held = within(inbound.receive()).await.unwrap();
    within(outbound.close()).await;
    let ended = within(inbound.receive()).await;
    assert!(
        matches!(ended, Err(Error::Closed(CloseReason::Peer))),
        "{adapter:?}: {ended:?}"
    );
    assert_eq!(held.bytes(), frame(64, 0x21).as_slice());
}

/// A sender that closes its link while the receiver has a free buffer is read by the receiver as the peer's close,
/// by name, on every adapter; on QUIC a connection dropped before the peer had the end of both streams read as a lost
/// connection instead.
async fn a_senders_close_reads_as_the_peers_close(adapter: Adapter) {
    the_senders_close_reads_as_the_peers_close(adapter, 2).await;
}

on_every_adapter!(a_senders_close_reads_as_the_peers_close =>
    lifetime_6__a_senders_close_reads_as_the_peers_close_on_memory: Adapter::Memory,
    lifetime_6__a_senders_close_reads_as_the_peers_close_on_tcp: Adapter::Tcp,
    lifetime_6__a_senders_close_reads_as_the_peers_close_on_tls: Adapter::Tls,
    lifetime_6__a_senders_close_reads_as_the_peers_close_on_quic: Adapter::Quic,
);

/// A sender that closes its link while the receiver holds its whole decode window, a window of one
/// with that frame held, is still read as the peer's close. The reader sees the stream end without
/// a free buffer. A reader that took its buffer before it read never saw the end, so `receive`
/// waited out its timeout on a link the peer had closed.
async fn a_senders_close_reads_as_the_peers_close_while_the_window_is_held(adapter: Adapter) {
    the_senders_close_reads_as_the_peers_close(adapter, 1).await;
}

on_every_adapter!(a_senders_close_reads_as_the_peers_close_while_the_window_is_held =>
    lifetime_9__a_senders_close_reads_as_the_peers_close_while_the_window_is_held_on_memory: Adapter::Memory,
    lifetime_9__a_senders_close_reads_as_the_peers_close_while_the_window_is_held_on_tcp: Adapter::Tcp,
    lifetime_9__a_senders_close_reads_as_the_peers_close_while_the_window_is_held_on_tls: Adapter::Tls,
    lifetime_9__a_senders_close_reads_as_the_peers_close_while_the_window_is_held_on_quic: Adapter::Quic,
);

/// Wait until the receiver has read the prefix of a `priority` frame and taken a buffer for it, so the frame has
/// started on the wire.
async fn started(inbound: &Inbound, priority: Priority) {
    within(async {
        while inbound.buffers_out(priority) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await;
}

/// A sender that closes its link while a 2 MiB decode frame overtakes an 8 MiB prefill frame
/// written in slices of 4 KiB, each started on the wire, finishes both. The receiver gets each
/// frame whole, both tickets report them written, and the receiver reads the close as the peer's. A
/// close that cut what it found started left the receiver reading a stream's end inside a frame, a
/// protocol fault that also stopped its reader of the other stream and lost the frame there.
async fn a_close_finishes_the_frames_it_started(adapter: Adapter) {
    let config = TransportConfig {
        memory_pipe_bytes: case(4096),
        prefill_queue_limit_bytes: case(4096),
        ..PRODUCTION
    };
    let Link {
        outbound,
        inbound,
        _endpoints,
        ..
    } = link(adapter, config).await;
    let prefill = frame(8 << 20, 0x7C);
    // units: the largest decode frame, 2 MiB, less the 14-byte prefix and the 32-byte header
    let decode = frame(2_097_106, 0x7D);
    let mut prefill_ticket = send(&outbound, Priority::Prefill, &prefill).await;
    started(&inbound, Priority::Prefill).await;
    let mut decode_ticket = send(&outbound, Priority::Decode, &decode).await;
    started(&inbound, Priority::Decode).await;
    let ((), (first, second, ended)) = within(async {
        tokio::join!(outbound.close(), async {
            (
                inbound.receive().await,
                inbound.receive().await,
                inbound.receive().await,
            )
        })
    })
    .await;
    let first = first.expect("the first receive after the close failed, so a frame was cut");
    let second = second.expect("the second receive after the close failed, so a frame was cut");
    let mut arrived = [&first, &second].map(|frame| (frame.priority(), frame.bytes()));
    // why: which whole frame the receiver delivers first depends on scheduling, not on the close
    arrived.sort_by_key(|(priority, _)| *priority != Priority::Decode);
    assert!(
        arrived
            == [
                (Priority::Decode, decode.as_slice()),
                (Priority::Prefill, prefill.as_slice())
            ],
        "{adapter:?}: the frames arrived as {:?}",
        arrived.map(|(priority, bytes)| (priority, bytes.len()))
    );
    assert!(
        matches!(ended, Err(Error::Closed(CloseReason::Peer))),
        "{adapter:?}: {ended:?}"
    );
    assert_eq!(
        (
            within(decode_ticket.written()).await,
            within(prefill_ticket.written()).await
        ),
        (Ok(()), Ok(())),
        "{adapter:?}"
    );
}

on_every_adapter!(a_close_finishes_the_frames_it_started =>
    lifetime_11__a_close_finishes_the_frames_it_started_on_memory: Adapter::Memory,
    lifetime_11__a_close_finishes_the_frames_it_started_on_tcp: Adapter::Tcp,
    lifetime_11__a_close_finishes_the_frames_it_started_on_tls: Adapter::Tls,
    lifetime_11__a_close_finishes_the_frames_it_started_on_quic: Adapter::Quic,
);

/// A decode frame submitted while a large prefill frame is being written is written first. The
/// egress owner gives way at the next slice of the prefill frame.
#[test]
fn priority_1__a_decode_frame_overtakes_a_prefill_frame_in_progress() {
    // why: the receiver's tasks run on a runtime of their own that nothing drives while the case submits the decode
    // frame and reads the prefill buffer, so the prefill frame waits at the full pipe and is in progress for certain
    // at both. With the receiver on the sender's runtime, a machine busy enough to keep the case's thread off the CPU
    // let the whole frame through first
    let sending = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let held = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let config = TransportConfig {
        memory_pipe_bytes: pluralis_transport::config::Sourced {
            value: 4096,
            source: "the case",
        },
        prefill_queue_limit_bytes: pluralis_transport::config::Sourced {
            value: 4096,
            source: "the case",
        },
        ..PRODUCTION
    };
    let network = MemoryNetwork::new();
    let sender = MemoryEndpoint::bind(&network, "sender", config).unwrap();
    let receiver = MemoryEndpoint::bind(&network, "receiver", config).unwrap();
    let outbound = sending
        .block_on(within(sender.open(&receiver.local_address())))
        .unwrap();
    let inbound = held.block_on(async {
        let inbound = within(receiver.accept()).await.unwrap();
        within(async {
            while Priority::ALL
                .iter()
                .any(|&priority| outbound.credit(priority).limit == 0)
            {
                tokio::task::yield_now().await;
            }
        })
        .await;
        inbound
    });
    let mut prefill = sending.block_on(async {
        let prefill = send(&outbound, Priority::Prefill, &frame(8 << 20, 0x77)).await;
        within(async {
            while outbound.credit(Priority::Prefill).sent == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await;
        let mut decode = send(&outbound, Priority::Decode, &frame(64, 0x11)).await;
        tokio::time::timeout(PATIENCE, decode.written())
            .await
            .expect("the decode frame waited behind the prefill frame")
            .unwrap();
        prefill
    });
    assert_eq!(
        outbound.credit(Priority::Prefill).buffers_out,
        1,
        "the prefill frame finished first"
    );
    held.block_on(async {
        let first = within(inbound.receive()).await.unwrap();
        assert_eq!(first.priority(), Priority::Decode);
        within(prefill.written()).await.unwrap();
        let second = within(inbound.receive()).await.unwrap();
        assert_eq!(second.bytes(), frame(8 << 20, 0x77).as_slice());
    });
}

/// An accepted link names who opened it. For QUIC that is the dialling endpoint's id and for TLS
/// its public key, each authenticated by the handshake. For TCP it is the dialling socket's
/// address, and for memory it is the dialling endpoint's name. A stage that could not tell its
/// predecessor from any other node could not refuse a link its manifest does not name.
async fn an_accepted_link_names_its_dialler(adapter: Adapter) {
    let Link {
        inbound,
        dialler,
        _endpoints,
        ..
    } = link(adapter, PRODUCTION).await;
    assert!(
        inbound.peer().starts_with(&dialler),
        "{adapter:?}: {:?} does not name {dialler:?}",
        inbound.peer()
    );
}

on_every_adapter!(an_accepted_link_names_its_dialler =>
    peer_1__an_accepted_link_names_its_dialler_on_memory: Adapter::Memory,
    peer_1__an_accepted_link_names_its_dialler_on_tcp: Adapter::Tcp,
    peer_1__an_accepted_link_names_its_dialler_on_tls: Adapter::Tls,
    peer_1__an_accepted_link_names_its_dialler_on_quic: Adapter::Quic,
);
