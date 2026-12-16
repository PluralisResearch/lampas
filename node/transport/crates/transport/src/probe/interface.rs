//! The egress interface's kind, from what the kernel writes for it under `/sys/class/net`.

use std::io;
use std::path::Path;

use pluralis_contracts::probe_report::InterfaceKind;

use super::ProbeError;

/// The kernel's `IFF_TAP`, which a tun or tap device's `tun_flags` carries for a tap.
const IFF_TAP: u32 = 0x0002;
/// `ARPHRD_PPP`, the link type in a ppp device's `type` file.
const ARPHRD_PPP: &str = "512";
/// Linux's `IFNAMSIZ` less its terminating byte.
const MAX_INTERFACE_NAME: usize = 15;

/// The kind of the network interface `name`, read from the kernel's `sysfs` tree at `root` (`/sys/class/net` on a
/// box): WireGuard and Wi-Fi by `DEVTYPE` in `uevent`, a tun or tap device by its `tun_flags` file, a ppp device by
/// its link type, 512, and anything else as other. Kinds, not names, so a WireGuard device with a name of its own is
/// still one.
///
/// # Errors
///
/// [`ProbeError::Interface`] for a name the kernel can't hold or no interface of that name.
pub fn interface_kind(root: &Path, name: &str) -> Result<InterfaceKind, ProbeError> {
    let refuse = |detail: &str| ProbeError::Interface {
        name: name.to_owned(),
        detail: detail.to_owned(),
    };
    let valid = !name.is_empty()
        && name.len() <= MAX_INTERFACE_NAME
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|byte| byte.is_ascii_graphic() && byte != b'/');
    if !valid {
        return Err(refuse("is not an interface name the kernel can hold"));
    }
    let device = root.join(name);
    if !device.is_dir() {
        return Err(refuse("is not one of this machine's interfaces"));
    }
    let read = |file: &str| match std::fs::read_to_string(device.join(file)) {
        Ok(text) => Ok(Some(text)),
        // boundary: sysfs; a device without the attribute has none to read
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(refuse(&format!("couldn't be read ({file}: {error})"))),
    };
    if let Some(uevent) = read("uevent")? {
        for line in uevent.lines() {
            match line.trim() {
                "DEVTYPE=wireguard" => return Ok(InterfaceKind::Wireguard),
                "DEVTYPE=wlan" => return Ok(InterfaceKind::Wlan),
                _ => {}
            }
        }
    }
    if let Some(flags) = read("tun_flags")? {
        let digits = flags.trim().trim_start_matches("0x");
        let flags = u32::from_str_radix(digits, 16)
            .map_err(|error| refuse(&format!("has tun_flags {flags:?} ({error})")))?;
        return Ok(if flags & IFF_TAP == IFF_TAP {
            InterfaceKind::Tap
        } else {
            InterfaceKind::Tun
        });
    }
    if read("type")?.is_some_and(|link_type| link_type.trim() == ARPHRD_PPP) {
        return Ok(InterfaceKind::Ppp);
    }
    Ok(InterfaceKind::Other)
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use pluralis_contracts::probe_report::InterfaceKind;

    use std::path::PathBuf;

    use super::interface_kind;
    use crate::probe::ProbeError;

    /// A fake sysfs tree, removed when the test ends, an assertion's panic included.
    struct Tree(PathBuf);

    impl Drop for Tree {
        fn drop(&mut self) {
            // why: a tree left behind under the temp dir harms nothing, and a drop has nowhere to report to
            let _removed = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Each device's kind comes from the files the kernel writes for it, never from its name: a VPN named like a
    /// wired card still reads as a VPN, and a PPPoE line or a Wi-Fi card reads as its own kind, which decides
    /// nothing. A name the kernel can't hold, a dot or dot-dot name that would read another directory, and a name
    /// no device has are each refused.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "miri's isolation refuses the fake sysfs tree this test writes"
    )]
    fn netclass_2__the_interface_kind_comes_from_sysfs() {
        type Device = (
            &'static str,
            &'static [(&'static str, &'static str)],
            InterfaceKind,
        );
        let tree = Tree(std::env::temp_dir().join(format!("probe-sysfs-{}", std::process::id())));
        let root = &tree.0;
        let devices: [Device; 7] = [
            (
                "nordlynx",
                &[
                    ("uevent", "DEVTYPE=wireguard\nINTERFACE=nordlynx\n"),
                    ("type", "65534\n"),
                ],
                InterfaceKind::Wireguard,
            ),
            (
                "tailscale0",
                &[
                    ("uevent", "INTERFACE=tailscale0\n"),
                    ("tun_flags", "0x1001\n"),
                    ("type", "65534\n"),
                ],
                InterfaceKind::Tun,
            ),
            (
                "tap0",
                &[
                    ("uevent", "INTERFACE=tap0\n"),
                    ("tun_flags", "0x1002\n"),
                    ("type", "1\n"),
                ],
                InterfaceKind::Tap,
            ),
            (
                "ppp0",
                &[("uevent", "INTERFACE=ppp0\n"), ("type", "512\n")],
                InterfaceKind::Ppp,
            ),
            (
                "wlan0",
                &[
                    ("uevent", "DEVTYPE=wlan\nINTERFACE=wlan0\n"),
                    ("type", "1\n"),
                ],
                InterfaceKind::Wlan,
            ),
            (
                "eth0",
                &[("uevent", "INTERFACE=eth0\n"), ("type", "1\n")],
                InterfaceKind::Other,
            ),
            ("bare0", &[], InterfaceKind::Other),
        ];
        for (name, files, expected) in devices {
            let device = root.join(name);
            std::fs::create_dir_all(&device).unwrap();
            for (file, text) in files {
                std::fs::write(device.join(file), text).unwrap();
            }
            assert_eq!(interface_kind(root, name).unwrap(), expected, "{name}");
        }
        for name in ["", ".", "..", "../eth0", "a-name-past-15-bytes", "missing0"] {
            assert!(
                matches!(
                    interface_kind(root, name),
                    Err(ProbeError::Interface { .. })
                ),
                "{name:?}"
            );
        }
    }
}
