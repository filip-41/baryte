//! Shared `no_std + alloc` URL, query-string, logfmt, IP address, and CIDR helpers
//! using `core::net::{IpAddr, Ipv4Addr, Ipv6Addr}`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use super::encoding::url_decode_bytes;

/// Parsed RFC 3986 URL components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedUrl {
    /// Scheme (lowercase, e.g. `"https"`).
    pub scheme: Option<String>,
    /// Userinfo before `@` if present.
    pub userinfo: Option<String>,
    /// Hostname or bracketed IPv6 literal.
    pub host: Option<String>,
    /// Explicit TCP/UDP port number if present.
    pub port: Option<u16>,
    /// Path component (e.g. `"/api/v1"`).
    pub path: String,
    /// Raw query string without leading `?`.
    pub query: Option<String>,
    /// Raw fragment without leading `#`.
    pub fragment: Option<String>,
}

/// Parses a URL string into structured components.
pub(crate) fn parse_url(input: &str) -> Result<ParsedUrl, &'static str> {
    let (rest, fragment) = match input.split_once('#') {
        Some((a, b)) => (a, Some(String::from(b))),
        None => (input, None),
    };
    let (rest, query) = match rest.split_once('?') {
        Some((a, b)) => (a, Some(String::from(b))),
        None => (rest, None),
    };
    let (scheme, after_scheme) = if let Some(idx) = rest.find("://") {
        let sc = &rest[..idx];
        if sc.is_empty()
            || !sc.as_bytes()[0].is_ascii_alphabetic()
            || !sc
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
        {
            return Err("parse_url: invalid scheme");
        }
        (Some(sc.to_ascii_lowercase()), &rest[idx + 3..])
    } else {
        (None, rest)
    };
    let (userinfo, host, port, path) = if scheme.is_some() || after_scheme.starts_with("//") {
        let auth_rest = after_scheme.strip_prefix("//").unwrap_or(after_scheme);
        let (authority, path_part) = match auth_rest.find('/') {
            Some(i) => (&auth_rest[..i], &auth_rest[i..]),
            None => (auth_rest, ""),
        };
        let (userinfo, hostport) = match authority.rsplit_once('@') {
            Some((u, hp)) => (Some(String::from(u)), hp),
            None => (None, authority),
        };
        let (host_str, port) = if let Some(after_open) = hostport.strip_prefix('[') {
            let close = after_open
                .find(']')
                .ok_or("parse_url: unterminated IPv6 host")?;
            let h = &after_open[..close];
            let tail = &after_open[close + 1..];
            let port = if let Some(p) = tail.strip_prefix(':') {
                if p.is_empty() {
                    None
                } else {
                    Some(p.parse::<u16>().map_err(|_| "parse_url: invalid port")?)
                }
            } else if tail.is_empty() {
                None
            } else {
                return Err("parse_url: unexpected trailing host characters");
            };
            (h, port)
        } else if let Some((h, p)) = hostport.rsplit_once(':') {
            let port = if p.is_empty() {
                None
            } else {
                Some(p.parse::<u16>().map_err(|_| "parse_url: invalid port")?)
            };
            (h, port)
        } else {
            (hostport, None)
        };
        let host = (!host_str.is_empty()).then(|| String::from(host_str));
        (userinfo, host, port, String::from(path_part))
    } else {
        (None, None, None, String::from(after_scheme))
    };
    Ok(ParsedUrl {
        scheme,
        userinfo,
        host,
        port,
        path,
        query,
        fragment,
    })
}

fn decode_query_component(raw: &str) -> String {
    let plus_spaces: Vec<u8> = raw
        .bytes()
        .map(|b| if b == b'+' { b' ' } else { b })
        .collect();
    url_decode_bytes(&plus_spaces)
        .and_then(|v| String::from_utf8(v).ok())
        .unwrap_or_else(|| String::from_utf8_lossy(&plus_spaces).into_owned())
}

/// Parses a URL query string (`a=1&b=hello+world`, with optional leading `?`) into key-value pairs.
#[must_use]
pub(crate) fn parse_query_string(input: &str) -> Vec<(String, String)> {
    let s = input.strip_prefix('?').unwrap_or(input);
    if s.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for pair in s.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (decode_query_component(k), decode_query_component(v)),
            None => (decode_query_component(pair), String::new()),
        };
        out.push((k, v));
    }
    out
}

/// Parses a `key=value key2="quoted value"` logfmt line into ordered key-value pairs.
pub(crate) fn parse_logfmt(input: &str) -> Result<Vec<(String, String)>, &'static str> {
    let bytes = input.as_bytes();
    let (mut i, n) = (0usize, bytes.len());
    let mut out = Vec::new();
    while i < n {
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let kstart = i;
        while i < n && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let key = String::from(&input[kstart..i]);
        if key.is_empty() {
            return Err("parse_logfmt: empty key");
        }
        if i >= n || bytes[i] != b'=' {
            out.push((key, String::from("true")));
            continue;
        }
        i += 1; // skip '='
        let val = if i < n && bytes[i] == b'"' {
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < n {
                if bytes[i] == b'\\' && i + 1 < n {
                    i += 1;
                    match bytes[i] {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        other => {
                            s.push('\\');
                            s.push(other as char);
                        }
                    }
                    i += 1;
                } else if bytes[i] == b'"' {
                    i += 1;
                    closed = true;
                    break;
                } else {
                    let ch = input[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            if !closed {
                return Err("parse_logfmt: unterminated quoted value");
            }
            s
        } else {
            let vstart = i;
            while i < n && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            String::from(&input[vstart..i])
        };
        out.push((key, val));
    }
    Ok(out)
}

/// Returns `true` if `s` is a valid IPv4 or IPv6 address.
#[inline]
#[must_use]
pub(crate) fn ip_valid(s: &str) -> bool {
    s.parse::<IpAddr>().is_ok()
}

/// Returns the canonical normalized IPv4 or compressed IPv6 string representation.
pub(crate) fn ip_canonical(s: &str) -> Result<String, &'static str> {
    let ip: IpAddr = s.parse().map_err(|_| "ip_canonical: invalid IP address")?;
    Ok(alloc::format!("{ip}"))
}

fn classify_v4(v4: Ipv4Addr) -> &'static str {
    let o = v4.octets();
    if v4.is_unspecified() {
        "unspecified"
    } else if v4.is_loopback() {
        "loopback"
    } else if v4.is_link_local() {
        "link-local"
    } else if v4.is_multicast() {
        "multicast"
    } else if v4.is_private() || (o[0] == 100 && (o[1] & 0xc0) == 64) {
        "private"
    } else {
        "global"
    }
}

/// Classifies an IPv4 or IPv6 address into `'loopback'`, `'private'`, `'link-local'`,
/// `'multicast'`, `'unspecified'`, or `'global'` (unmapping `::ffff:a.b.c.d` to IPv4).
pub(crate) fn ip_class(s: &str) -> Result<&'static str, &'static str> {
    let ip: IpAddr = s.parse().map_err(|_| "ip_class: invalid IP address")?;
    Ok(match ip {
        IpAddr::V4(v4) => classify_v4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return Ok(classify_v4(v4));
            }
            let segs = v6.segments();
            if v6.is_unspecified() {
                "unspecified"
            } else if v6.is_loopback() {
                "loopback"
            } else if v6.is_multicast() {
                "multicast"
            } else if (segs[0] & 0xffc0) == 0xfe80 {
                "link-local"
            } else if (segs[0] & 0xfe00) == 0xfc00 {
                "private"
            } else {
                "global"
            }
        }
    })
}

/// Returns `true` if IP address `addr` belongs to network `cidr` (e.g. `"10.0.0.0/8"`).
/// Treats IPv4-mapped IPv6 addresses as IPv6 (does not match IPv4 CIDRs).
pub(crate) fn ip_in_cidr(addr: &str, cidr: &str) -> Result<bool, &'static str> {
    let ip: IpAddr = addr.parse().map_err(|_| "ip_in_cidr: invalid IP address")?;
    let (net_s, prefix_s) = cidr
        .split_once('/')
        .ok_or("ip_in_cidr: expected CIDR notation 'addr/prefix'")?;
    let net: IpAddr = net_s
        .parse()
        .map_err(|_| "ip_in_cidr: invalid CIDR network")?;
    let prefix: u32 = prefix_s
        .parse()
        .map_err(|_| "ip_in_cidr: invalid CIDR prefix length")?;
    match (ip, net) {
        (IpAddr::V4(a), IpAddr::V4(n)) => {
            if prefix > 32 {
                return Err("ip_in_cidr: IPv4 prefix length > 32");
            }
            if prefix == 0 {
                return Ok(true);
            }
            let mask = !0u32 << (32 - prefix);
            Ok((u32::from(a) & mask) == (u32::from(n) & mask))
        }
        (IpAddr::V6(a), IpAddr::V6(n)) => {
            if prefix > 128 {
                return Err("ip_in_cidr: IPv6 prefix length > 128");
            }
            if prefix == 0 {
                return Ok(true);
            }
            let mask = !0u128 << (128 - prefix);
            let ua = u128::from_be_bytes(Ipv6Addr::octets(&a));
            let un = u128::from_be_bytes(Ipv6Addr::octets(&n));
            Ok((ua & mask) == (un & mask))
        }
        _ => Ok(false),
    }
}
