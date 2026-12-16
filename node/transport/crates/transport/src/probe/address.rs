//! Which addresses a probe may aim at: a dial-back or a listed address must be global unicast, one the box can hold
//! on the public internet.

use std::net::{IpAddr, Ipv4Addr};

/// 100.64.0.0/10, the shared address space RFC 6598 sets aside for carrier NATs.
pub(super) fn is_shared(ip: Ipv4Addr) -> bool {
    let [first, second, ..] = ip.octets();
    first == 100 && second & 0xc0 == 64
}

/// Whether `ip` is a global unicast address: one a box can hold on the public internet, never a loopback, private,
/// link-local, shared, documentation, benchmarking, reserved, multicast or unspecified address. The standard
/// library's `is_global` is unstable, so the ranges are the IANA special-purpose registries' (RFC 6890). In IPv6 that
/// is `2000::/3`, the global unicast space, less the IETF protocol assignments `2001::/23` (benchmarking's
/// `2001:2::/48`, Teredo and ORCHID among them) and the documentation ranges `2001:db8::/32` and `3fff::/20`
/// (RFC 9637).
#[must_use]
pub fn is_global_unicast(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => {
            let [first, second, third, _] = ip.octets();
            !(ip.is_unspecified()
                || ip.is_loopback()
                || ip.is_private()
                || ip.is_link_local()
                || ip.is_multicast()
                || ip.is_broadcast()
                || ip.is_documentation()
                || is_shared(ip)
                || first == 0
                || first >= 240
                || (first == 192 && second == 0 && third == 0)
                || (first == 198 && second & 0xfe == 18))
        }
        IpAddr::V6(ip) => {
            let [first, second, ..] = ip.segments();
            first & 0xe000 == 0x2000
                && !(first == 0x2001 && (second < 0x0200 || second == 0x0db8))
                && !(first == 0x3fff && second & 0xf000 == 0)
        }
    }
}

#[cfg(test)]
#[expect(
    non_snake_case,
    reason = "the assertion id leads each test name, joined to the rest by a double underscore"
)]
mod tests {
    use std::net::IpAddr;

    use super::is_global_unicast;

    fn ip(text: &str) -> IpAddr {
        text.parse().unwrap()
    }

    /// Only a global unicast address can be a dial-back's target, so none leaves for a private, shared,
    /// documentation or loopback address that might be another machine's.
    #[test]
    fn netclass_3__a_dial_back_target_is_global_unicast() {
        let global = [
            "11.0.0.20",
            "8.8.8.8",
            "2a01:4f8::1",
            "2001:200::1",
            "3fff:1000::1",
        ];
        let not_global = [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.2",
            "100.64.0.1",
            "169.254.1.1",
            "192.0.2.1",
            "198.51.100.1",
            "203.0.113.1",
            "198.18.0.1",
            "192.0.0.8",
            "0.1.2.3",
            "240.0.0.1",
            "255.255.255.255",
            "224.0.0.1",
            "::1",
            "fe80::1",
            "fd00::1",
            "2001:db8::1",
            "3fff::1",
            "2001:2::1",
            "2001::1",
            "2001:1ff::1",
            "::ffff:8.8.8.8",
            "ff02::1",
        ];
        for address in global {
            assert!(is_global_unicast(ip(address)), "{address}");
        }
        for address in not_global {
            assert!(!is_global_unicast(ip(address)), "{address}");
        }
    }
}
