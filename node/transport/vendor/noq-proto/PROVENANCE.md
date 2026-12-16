# The vendored noq-proto

noq-proto is the QUIC state machine under Iroh 1.4.0 and noq 1.4.0, the production transport.
This folder holds its crates.io package, version 1.4.0, and the workspace's `Cargo.toml` builds it
in place of the registry's copy through `[patch.crates-io]`. It's here so the transport can carry a fix that upstream
has merged but not yet released, as a file replaced by upstream's own, and a change of our own, a setting off by
default for a fix upstream has open but not merged, which this page names line for line; the table names the upstream
of every file. Every other file is copied byte for byte, and nothing here is formatted or linted. VENDOR-1
(`tests/lint/test_vendor.py`) checks each file's SHA-256 against the digest below, so any other edit in place fails
the lint lane.

## Why the folder is excluded from the gates

This is third-party code kept as upstream published it, so that VENDOR-1 can pin its bytes and a diff against the
package shows only what upstream changed since. The same reason is written at each exclusion:

- the workspace's `exclude` in `Cargo.toml`, so cargo builds the crate only as the transport's dependency, with the
  features Iroh enables, and never as a workspace member whose own features `all-features` would turn on;
- `node/transport/supply-chain/config.toml`, whose `audit-as-crates-io` holds the copy to cargo vet's exemption for
  the 1.4.0 package;
- `.pre-commit-config.yaml`, whose two fixers would add the final newline `.cargo_vcs_info.json` lacks and strip the
  trailing whitespace of `src/config/transport.rs`;
- `tools/lint/repo_files.py`, so the hard checks never read upstream's comments.

## The package

`noq-proto` 1.4.0 from crates.io, published on 2026-10-20 from github.com/n0-computer/noq at the tag `noq-v1.4.0`,
commit `34f75c49f93de5e2ff943483cabc5b6d0c5df918` (its `.cargo_vcs_info.json`). The `.crate` file's SHA-256 is
`c01a35be3ed37558c8db69554419f24eff8a63599b54f711bbe3863ec727c47d`, the checksum `Cargo.lock` recorded for the
registry's copy. Its licence is MIT OR Apache-2.0, and `LICENSE-MIT` and `LICENSE-APACHE` are here.

## The fix it carries

`src/connection/assembler.rs` is upstream's file at noq commit `3ff2822f9e6ef327501f75cd6bc0f7d0f3e9b76a`, the merge
of noq #866 ("coalesce contiguous chunks during defragment", a port of quinn #2814). No other commit between the tag
and #866 touches the file, so it is the 1.4.0 file with that change alone. In 1.4.0 a stream's receive assembler
compacts once more than 2,048 chunks wait unread and closes the connection with INTERNAL_ERROR "too many gaps in
stream buffer" if compaction leaves more than 1,024, but compaction never merges chunks that already fill their
packets. So a reader that fell about 2,048 full packets behind lost its connection with no packet lost (quinn #2809),
and the transport's 8 MiB stream window lets about 6,000 sit unread. With #866, compaction also merges contiguous
chunks smaller than the buffered bytes over 1,024, so in-order data of full packets compacts under the bound while
sparse fragments still meet it. Full packets that alternate with small chunks can still leave more than 1,024 after
compaction, as in 1.4.0. The bound itself, noq #823's guard against fragment flooding, is unchanged. IROH-8
(`crates/transport/tests/network/quic.rs`) is the regression test. noq #867, merged after it, fixes compaction for
unordered reads, which the transport never makes, and isn't carried.

## The change it carries

`src/congestion/bbr3/mod.rs` is the 1.4.0 file with one change of our own: a setting, `Bbr3Config::renew_app_limited`,
off by default, under which an acknowledgement that clears BBRv3's application-limited marker sets it again when it
reports the sender still application-limited. Off, `on_end_acks` runs 1.4.0's lines unchanged. The doc comments are
ours. The package's own tests build and pass with the change (`cargo test --offline --locked --lib` in this folder,
which no lane runs, since the folder is outside the workspace).

```diff
@@ struct Bbr3
     max_ack_delay: Duration,
+    /// Whether an ACK that clears `app_limited` sets it again while the sender is still
+    /// app-limited; see [`Bbr3Config::renew_app_limited`].
+    renew_app_limited: bool,
 }
@@ Bbr3::new
             max_ack_delay: Duration::from_millis(25),
+            renew_app_limited: config.renew_app_limited,
@@ Bbr3::on_end_acks
             if self.app_limited != 0 && self.delivered > self.app_limited {
                 self.app_limited = 0;
+                if app_limited && self.renew_app_limited {
+                    self.app_limited = Ord::max(self.delivered + self.inflight, 1);
+                }
             } else if app_limited {
                 self.app_limited = Ord::max(self.delivered + self.inflight, 1);
             }
@@ struct Bbr3Config
     default_cwnd_gain: Option<f64>,
+    renew_app_limited: bool,
 }
@@ impl Bbr3Config
+    /// Whether an ACK that clears the application-limited marker sets it again when it
+    /// reports the sender still app-limited, as draft-ietf-ccwg-bbr section 4.1.2.4 marks
+    /// every packet sent with nothing queued (noq issue #852).
+    ///
+    /// Off by default, which keeps noq-proto 1.4.0's behaviour.
+    pub fn renew_app_limited(&mut self, value: bool) -> &mut Self {
+        self.renew_app_limited = value;
+        self
+    }
@@ impl Default for Bbr3Config
             default_cwnd_gain: None,
+            renew_app_limited: false,
@@ test::test_probe_rng, the file's one Bbr3Config literal that names every field
             default_cwnd_gain: None,
+            renew_app_limited: false,
```

BBRv3 marks a packet application-limited when the sender had nothing more queued, and such a packet's delivery-rate
sample may raise the bandwidth estimate but never lower it. In 1.4.0 an acknowledgement that cleared the marker didn't
set it again, so every other small packet of an idle link (a keep-alive, a credit grant, a ping) counted as a real
sample. A few of them ended startup and replaced the estimate with a small packet's rate, and the next frame was paced
at that rate: on the QUIC against TCP benchmark's 33.5 ms paths the first 345,289 B frame after thirty 1 KiB pings took
1.9 to 5.3 s, and a frame after a 30 or 60 s idle 2.8 to 9.2 s. The draft marks every packet sent with nothing queued
(draft-ietf-ccwg-bbr, section 4.1.2.4). The renewal is noq issue #852, open; with the setting on, `on_end_acks` renews
the marker whenever the acknowledgement reports the sender application-limited, as the lines of quinn pull request
#2481 at its head `0ebaf7e2` do, which noq's maintainers have said they will take.

The transport turns the setting on only in its `AppLimited` and `Burst` pacing modes (`crates/transport/src/quic.rs`,
`controller`), and its production settings run `Stock`, so production runs 1.4.0's BBRv3. PACING-1 holds that, and
IROH-11 (`crates/transport/tests/network/quic.rs`) is the renewal's regression test.

The pull request's other changes aren't carried: its `ack_phase` reset, which no test here exercises, its startup
pacing taken from the first round trip (noq #800), which would slow a link that stays in startup, and its ProbeRTT line
for an application-limited sender.

## When to remove it

Once a noq-proto release holds every file below whose upstream is not the 1.4.0 package, and #852's fix, delete the
folder and the four exclusions above, and pin that release, with the pacing modes set from its own configuration.
Before pinning it, check whether it also carries #800's startup pacing, which would change how fast a link in startup
sends a frame.

## The files

| file | upstream | SHA-256 |
|---|---|---|
| `.cargo_vcs_info.json` | the 1.4.0 package | `384b9d92cbacd880f70681d594ea513c5765b3ef068c120905f0f255c0f2cf7a` |
| `Cargo.lock` | the 1.4.0 package | `169dd0dcebed428d9e1ef9e4cda533c13db4b2aa1ad68fc0d5934f89fb3af609` |
| `Cargo.toml` | the 1.4.0 package | `db336f696489dda6431e314aeffa81aa2ac5f9ec52b1271ad10ec48253f0a5ac` |
| `Cargo.toml.orig` | the 1.4.0 package | `6ca5e66cd104fda9a9ad68ed3ec8545798416e0454b6557da1037f1ab3317e1f` |
| `LICENSE-APACHE` | the 1.4.0 package | `a237a9d796dd30eebc8def7ee282c691be4c884454444510d702644f20669c15` |
| `LICENSE-MIT` | the 1.4.0 package | `9e654cd17a17880f43a84c9c024f9ca7a320ed906d521072c15aa2e8daff8df0` |
| `benches/send_buffer.rs` | the 1.4.0 package | `5e3f38256b9c0c70e7a60dd00b12e12bd35e170a50022338857c29502ebef561` |
| `clippy.toml` | the 1.4.0 package | `787603d71bc472ab9629f70f62aca07f194482d40257b427993400fb2882333b` |
| `proptest-regressions/tests/mod.txt` | the 1.4.0 package | `dc0e038b48bb31464198d2fd6cefe8009b8032fcbb2ef5165b564f499080430e` |
| `proptest-regressions/tests/proptests.txt` | the 1.4.0 package | `8d285d269189f99d1e1609446c8ad45a0cf77f2d4992353516ea298b991937a7` |
| `release.toml` | the 1.4.0 package | `6ff24ef095fab6d2fe42b85ba7b27949de0141f31d5b63630b8718b5fee5721c` |
| `src/address_discovery.rs` | the 1.4.0 package | `110eb221e5644b00818c7e1a38cfd825d6bae2ebe9d5a3762412faa95b970c40` |
| `src/bloom_token_log.rs` | the 1.4.0 package | `4d10a71a4553771353ba8668714b76548dabde627df988764500a6cee238ef2e` |
| `src/cid_generator.rs` | the 1.4.0 package | `d311796be69ac7bb9ce0ffd2ba967addcea8d98f51e0132bcf4e84a4a28e58bd` |
| `src/cid_queue.rs` | the 1.4.0 package | `f64e816d30c2bcc761ec2b099622cb4fa3578272862a03372eb225a63402b83f` |
| `src/coding.rs` | the 1.4.0 package | `c0a8799360980b5cc996686a18eb6ee98a9bd77613cdacc8184ff55c919973e8` |
| `src/config/mod.rs` | the 1.4.0 package | `1751588a901323e08c99756e0e859622a481115881b435d7e6decd2ce882e709` |
| `src/config/qlog.rs` | the 1.4.0 package | `fe1aae0694736343f8ca26f06d4eb06de3f16c31e9364c7ce9408361ea42438d` |
| `src/config/transport.rs` | the 1.4.0 package | `002fa1c44db3bd0e0da48b7fcd3545cd3cc92e02376af09f951b75501e7994dc` |
| `src/congestion/bbr3/max_filter.rs` | the 1.4.0 package | `1efc1694dab27a78e1cdbd688cb4e51ee29510d81b63150eccdf637dbd268963` |
| `src/congestion/bbr3/mod.rs` | the 1.4.0 package, with the change above | `76d364a3dfe1b90ebfda4aa4b3270344541ad559f3eab58ba172e1f9f5fa875a` |
| `src/congestion/cubic.rs` | the 1.4.0 package | `de253ba54ca4763eb0b54b825c7ec3aaaa4d6eb26eab97473722e37abe0e4e5d` |
| `src/congestion/new_reno.rs` | the 1.4.0 package | `17329762ab9b4c734dac0d958dba9e27b93fdfa3226022a8a6d3ec3961e0804d` |
| `src/congestion.rs` | the 1.4.0 package | `18aef533818655b07c3a18f1121341e64cc907595e660f93d137f22740339dca` |
| `src/connection/ack_frequency.rs` | the 1.4.0 package | `ec99413e4cf0e84ac7c2da0b1214379823145f9911a946f769561e883812ef6d` |
| `src/connection/assembler.rs` | noq commit 3ff2822f9, noq #866 | `d34b3525121fbb02f489b68c96033256958efa26f2a6cddc12f18360458625db` |
| `src/connection/cid_state.rs` | the 1.4.0 package | `ab9afd987f0945f5887ea3e5fed0ff5671154b92c948c6f6505151e989765d0d` |
| `src/connection/datagrams.rs` | the 1.4.0 package | `1a5c75417cb95237ffc03a77c624cb344c79c85de99d8ba3055cb0c13fee1f60` |
| `src/connection/mod.rs` | the 1.4.0 package | `5379e9066850a1528ae33555a6fa18bc12991afce5f64463067a1ff7650879fd` |
| `src/connection/mtud.rs` | the 1.4.0 package | `045695323afdb23c0c86465ad64cac2c76fa0114d13e0aca9fdf121f976cf11e` |
| `src/connection/pacing.rs` | the 1.4.0 package | `b424ed5226b867b5c96383649bf383bd3f9a35842d8d34f311a07db50a6cb48a` |
| `src/connection/packet_builder.rs` | the 1.4.0 package | `f4689266c775568619640f813f6847e8d79dff05fe66127649a9a30008c1e364` |
| `src/connection/packet_crypto.rs` | the 1.4.0 package | `1f056e4389e25251e97ae83fc4251e4b1ee96726fdd5acf272031a44b27cd778` |
| `src/connection/paths.rs` | the 1.4.0 package | `ec5ac92ff023c7938fb38b2c48638fdda055a70941c1fb39c3c7dcabca8b2746` |
| `src/connection/qlog.rs` | the 1.4.0 package | `42a1f27193513d7078a2aadcc485d7dfee4f00085742c20f3e6223caf64bf5bc` |
| `src/connection/send_buffer.rs` | the 1.4.0 package | `416065d266e90040173cb3ab845f21ef90248973cd711ea5ed6639b300bb9e3c` |
| `src/connection/spaces.rs` | the 1.4.0 package | `5fbe2dea4b51218ddec558ca89e3a7792d89271b67841d63ec5751edbc8b3f65` |
| `src/connection/state.rs` | the 1.4.0 package | `aa37c010de83b4452e4a443cbdc319d1c4f60181ee933f469f3fa600a4e6e858` |
| `src/connection/stats.rs` | the 1.4.0 package | `ee191ee02f7adfe31ca2b5e4bbd55040a96468c4d379c5b6fab6597bdc6e0faa` |
| `src/connection/streams/mod.rs` | the 1.4.0 package | `aeebcbf99fabfe63a4efab96b655f08a56ca36c42b81e27df6c94b483ece9df6` |
| `src/connection/streams/recv.rs` | the 1.4.0 package | `8943ffee813a0c8330e03066eb7c736b20094dff99af7c2bedd4f10e189123c0` |
| `src/connection/streams/send.rs` | the 1.4.0 package | `20092ebfef0245c71976256a9b869aa63f846794987193be09247c2be9ebb995` |
| `src/connection/streams/state.rs` | the 1.4.0 package | `4fb46975d0278304586d2fdeba17fa9b443743b1789032714d7f176d18bf7e11` |
| `src/connection/timer.rs` | the 1.4.0 package | `a9aadeb67db649dced29a04e3afec6d0cc94a148fcc93d583475f1ede30d3616` |
| `src/connection/transmit_buf.rs` | the 1.4.0 package | `cb98ef8aa97a9060c69651aaa9f9194a490ecb3c30084664e418170fcb2e2847` |
| `src/constant_time.rs` | the 1.4.0 package | `35540c4e65fc083894bfedcb811c3495cd5f4168d2f1c25b73cdcdcfe3a44f3b` |
| `src/crypto/ring_like.rs` | the 1.4.0 package | `da67763e2572bca95cfe13c570502e29e19e9941da05a7db8b8918f132719393` |
| `src/crypto/rustls.rs` | the 1.4.0 package | `946fba479ff6c1c2c8d200db8c889c5d65ad7b152aac0a411826d2a02ca37919` |
| `src/crypto.rs` | the 1.4.0 package | `6e9e9ab075a5c4dd3d5d7d6fe08bcfa91b503d9f71168341627fb7a7fc84aacb` |
| `src/endpoint.rs` | the 1.4.0 package | `0268cc1c281ba63d59db8d087c09827db5f15d870e7f4bd27b6c9efff630321c` |
| `src/frame.rs` | the 1.4.0 package | `e2623e9265081ffe4a1af68b8ce091a7de0fb63a53aa9d76f0854800ed0d6e12` |
| `src/lib.rs` | the 1.4.0 package | `d4ea26954fea51cb68daf7b342a906ec7ed696ce6da4a6b0f2e3bb701e743081` |
| `src/n0_nat_traversal.rs` | the 1.4.0 package | `466889ac25d9cacf0e1a8834d62622f22f82f5d62493cecc8ac0be29671c0e65` |
| `src/packet.rs` | the 1.4.0 package | `43951f851fa5be891fd2b24fe44846a019269f4ad1c63185785bbf4e62df9fd8` |
| `src/range_set/array_range_set.rs` | the 1.4.0 package | `2f7017be551920d5f3c7889d694c5a81f5eddec4e5663939d26dc710b3c2b9ac` |
| `src/range_set/mod.rs` | the 1.4.0 package | `28106c895de4b0ea0733842e2ea90911a4dac1ebd6b90ab195bb5c4f2bf4f84e` |
| `src/range_set/tests.rs` | the 1.4.0 package | `22c7dfcb5ca703729e5c669e4885369531cc4d9f312fdaf80aa01c0b0f818bc7` |
| `src/shared.rs` | the 1.4.0 package | `0760fb39ce7baf9a6c61bcfe1af2625406fe27fc65a63e91c7e875bc22558615` |
| `src/tests/encode_decode.rs` | the 1.4.0 package | `8d87aec27bbac349f4263e41f9db46c54f84bf658cce8a71e4d48deb52fe107e` |
| `src/tests/mod.rs` | the 1.4.0 package | `1cd88ba531782c1049ea55d4b29526c383c47f50f28d8f48d0e0c3f9378ba860` |
| `src/tests/multipath.rs` | the 1.4.0 package | `62b5b4e7a7af03aed8ed1d156fd6759a3aa685817a2869ce420c0208ccf6abae` |
| `src/tests/proptests.rs` | the 1.4.0 package | `0b4f0a25f225dcdbd506589c479d0d3fd987116f5096de9d8ad2ab7079844910` |
| `src/tests/random_interaction.rs` | the 1.4.0 package | `83adf7e724f435f0ba8ca53515370889d39cac44c4ffe86f9a14ba94679ea7bd` |
| `src/tests/token.rs` | the 1.4.0 package | `417bcbb236c963f0e595e44009b7ceba4f02873d170aafebc9a9004a56b861c9` |
| `src/tests/util.rs` | the 1.4.0 package | `33771c6df194276cdd8cece06fd137ec40bf2f6689e245def1d1c065fdc07bd2` |
| `src/token.rs` | the 1.4.0 package | `409226d60277b11e4f1f4c8d313570e098243b09559bea8997a3858691ac876d` |
| `src/token_memory_cache.rs` | the 1.4.0 package | `5c8916d3c5da2074196e7a7e7d0a207fb988618e492acbd531992a2a5ac74753` |
| `src/transport_error.rs` | the 1.4.0 package | `90a8fb4cf8c46dffc10dcecce6ab5d1bf8bd487d0f5ad9c94c239107ca4906e6` |
| `src/transport_parameters.rs` | the 1.4.0 package | `04fa0608dd4437a84463ffcc11e47525af6a3036170e3df3e05bea05ba566504` |
| `src/varint.rs` | the 1.4.0 package | `920408ecf0cf5ff130aeae58669715536d4f9a0658e9f7d2a841e80c1a7aeb78` |
