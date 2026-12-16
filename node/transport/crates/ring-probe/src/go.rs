//! The go file, which starts a ready probe's part: its predecessor's address on its first line and its successor's on
//! its second, each in the form its ready line printed, written whole with one rename by whoever starts the ring. On
//! TLS each address holds the key the probe pins its neighbour's handshakes to.

use std::io;
use std::path::Path;
use std::str::FromStr;
use std::time::Duration;

use pluralis_transport::Error as LinkError;
use tokio::time::{Instant, sleep};

use crate::Fault;
use crate::links::after;

/// The go file's name in the records folder.
const GO_FILE: &str = "go";
/// units: seconds; how long a probe waits for its go file once it is ready. The launcher writes the go files once it
/// has read every probe's ready line, a poll of each box over ssh, which takes seconds on a slow box.
const GO_WAIT: Duration = Duration::from_secs(300);
/// units: milliseconds between two looks for the go file.
const GO_POLL: Duration = Duration::from_millis(50);

/// Wait for the go file in `records` and read its two addresses, the predecessor's and the successor's, each in the
/// form of the probe's adapter; a fault when it never came within `GO_WAIT` or an address isn't in that form.
pub(crate) async fn addresses<A: FromStr<Err = LinkError>>(
    records: &Path,
) -> Result<(A, A), Fault> {
    let path = records.join(GO_FILE);
    let deadline = after(Instant::now(), GO_WAIT);
    let text = loop {
        match tokio::fs::read_to_string(&path).await {
            Ok(text) => break text,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                if Instant::now() >= deadline {
                    let waited = format!("it did not appear within {} s", GO_WAIT.as_secs());
                    return Err(Fault::Go(path, waited));
                }
                sleep(GO_POLL).await;
            }
            Err(error) => return Err(Fault::Go(path, error.to_string())),
        }
    };
    let mut lines = text.lines();
    let mut address = || {
        lines
            .next()
            .ok_or_else(|| "it holds fewer than two lines".to_owned())
            .and_then(|line| A::from_str(line.trim()).map_err(|error| error.to_string()))
    };
    let pair = address().and_then(|predecessor| Ok((predecessor, address()?)));
    pair.map_err(|detail| Fault::Go(path, detail))
}
