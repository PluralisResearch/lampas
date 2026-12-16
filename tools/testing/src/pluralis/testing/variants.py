"""The repackaged variants the publisher writes, by model id (`pluralis.testing.repackage`).

MiMo-V2.6-Pro-RL's per-layer variant: XiaomiMiMo/MiMo-V2.6-Pro-RL at revision 73875d00, which October's ring measured,
shards each routed layer's 384 experts over 128 files of three experts each (`model_pp0_ep<N>_shard0`), so a stage
that fetched upstream files would hold all 566 GB to serve about 73 GB. The variant writes one group of files per
layer, the embedding, the final norm with the output head, and DFlash's five layers, its fusion (`fc` and
`hidden_norm`, which every stage that taps reads) and its own final norm with the mask embedding. DFlash's tensors,
which upstream keeps in its own folder `dflash/`, take that folder as the prefix `dflash.` in the one index, and its
mask embedding comes out of `dflash/mask_embedding.pt`, a pickle of the vector and its token id, as
`dflash.mask_embedding`, refused unless it is the vector of the mask token and width DFlash's configuration names
(`mimo_v2.config`). The vision and audio encoders, the speech embeddings and MTP are left out, since the plugin
serves text and drafts with DFlash. Each upstream file's size and SHA-256 are those the revision's tree lists (an LFS
object id is the SHA-256 of its bytes), read from the Hub's tree on 2026-11-06. A routed layer's 8.07 GB pass one
PUT's 5 GB, so it is written as two files.
"""

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import torch

from pluralis.engine.plugins.checkpoint import Checkpoint
from pluralis.engine.plugins.mimo_v2.config import MIMO_V26_PRO_RL, MIMO_V26_PRO_RL_ID
from pluralis.testing.repackage import Group, PickledVector, RepackageError, UpstreamFile, Variant
from pluralis.testing.transfers import SINGLE_PUT_BYTES

MIMO_REPO: Final = "XiaomiMiMo/MiMo-V2.6-Pro-RL"
MIMO_REVISION: Final = "73875d00b30a89ef8cc353a0b60b0e9f9561952d"


def _upstream(path: str, size_bytes: int, sha256: str, prefix: str = "") -> UpstreamFile:
    return UpstreamFile(path=path, size_bytes=size_bytes, sha256=sha256, prefix=prefix)


# why: the upstream shards, one a line, each its size in bytes, SHA-256 and path as the revision's tree lists them
_SHARDS: Final = """
34362605520 457fbf20a75a776898037cbc0d9e7ca4ba09ff3dc9bd9f75d3fd87c5bbcc9126 model_pp0_ep0_shard0.safetensors
 4151335328 e267f008137b98e883fe0f8d1ffbfdd75e558ae33795f2104e21848c7faa7f3d model_pp0_ep1_shard0.safetensors
 4151335328 04db5974b8ec330e9ba7fac5cb1073961d2d0f56309686148a59e8896835bdb8 model_pp0_ep2_shard0.safetensors
 4151336160 49b3bf51cc5044201d6d0ecee480f04543f78d8104f638659cb801041017f0ce model_pp0_ep3_shard0.safetensors
 4151336576 58ac0432f6d004d27a4f6f218f36decfc6b468d804306c9e3549696d8ab15d33 model_pp0_ep4_shard0.safetensors
 4151336576 a2afb6b46360bd2335c8758a5a41ba662932fea8b8870506162ef868bff1af71 model_pp0_ep5_shard0.safetensors
 4151336576 2aefd52282850bb16f79d75231410729ec0cecdd25b313b756f849badd026fcf model_pp0_ep6_shard0.safetensors
 4151336576 c7216645761d5a604d3f7b782da3a2bc95d8264e760d16db801ca04fd7b3a5bd model_pp0_ep7_shard0.safetensors
 4151336576 f5b2ae624427bc38f84e2daff699bc00b1b4522511dd747363fbdaadbbf17554 model_pp0_ep8_shard0.safetensors
 4151336576 5a1a3774c6ee87607beeec078d052bdc57ab46e6412c813fc9d06f8a41d030d6 model_pp0_ep9_shard0.safetensors
 4151336576 24d80d06ac4323fd586edae385b7858d81ab65ca5d9775823ed210d40223efa4 model_pp0_ep10_shard0.safetensors
 4151336576 5ec6c79fa658de8fcad3e22a216ea4444386c161e2aa9079fe5d6504bf0e0a8c model_pp0_ep11_shard0.safetensors
 4151336576 0a114e99fd1e26f326103d4c6ff448c7c573a5a1f4dedee159f0c2dd60438474 model_pp0_ep12_shard0.safetensors
 4151336576 0f2c0187d9667bcfdc2b4c7f664b3327dc86682ceb94c5e924847baf6982a1c4 model_pp0_ep13_shard0.safetensors
 4151336576 c6566f9103300df43eb231897927147e2c733e20a904fc2eb03ea8f18e3804eb model_pp0_ep14_shard0.safetensors
 4151336576 336fe95d53dfb2d4f908a14df0c8c7a66e611f75870ca3024709d716842b9d81 model_pp0_ep15_shard0.safetensors
 4151336576 ab149f7efe13d70891d68ef4326dc8f4906a036dbd9568e63fe99f8d56ec08ba model_pp0_ep16_shard0.safetensors
 4151336576 c273f0b57f8b46c60f0d7416d9113c184563e06d68440155cfff4d0ce93fc09d model_pp0_ep17_shard0.safetensors
 4151336576 eac24bc4a64083c03ad618c9d6b3c01f04165a31286898cdfd8f7f69d1a2f0eb model_pp0_ep18_shard0.safetensors
 4151336576 b8af151d21d5f761cd1772647b29f5a107676bb977bc2488c131f07578945f61 model_pp0_ep19_shard0.safetensors
 4151336576 920b8f1bf257da2234e90a7425b882db60cfb6bc8dd9a0624de77d1a75bcfd6e model_pp0_ep20_shard0.safetensors
 4151336576 44dfe8476db67e98e666c03327c84c8c5702fa55199387915d11ca18d700b21f model_pp0_ep21_shard0.safetensors
 4151336576 7e6ded1cf3f6afce89e6899d7935c038f4350e14efbe11ec7f2faafcbd5adc06 model_pp0_ep22_shard0.safetensors
 4151336576 5db120d005e6296f35d5f83dedbac60ec50027f1b4eb5ac06dad990920fc9481 model_pp0_ep23_shard0.safetensors
 4151336576 4bcc389dfb838f075fae17a193e56aa5b18575c0e0612498e8a21bc97f51141a model_pp0_ep24_shard0.safetensors
 4151336576 8070ba6fabbaad5e685af3627658c5b662bd72717dab9a85a1321aaee9e4e6ed model_pp0_ep25_shard0.safetensors
 4151336576 379c98ff3c007d37601261226c6ad92f629c78cd95d57b1eb07515e6201ebdc0 model_pp0_ep26_shard0.safetensors
 4151336576 979dee4539972957bdbf8f124a48fe3236acf98752593dd00d796a22c69c97a0 model_pp0_ep27_shard0.safetensors
 4151336576 4c2ec47cd24f22a17b613e86f5160f9e98d310ecfc5e133a90a9d3a9a768c5ac model_pp0_ep28_shard0.safetensors
 4151336576 7da80d925a9f905ab146bc8d2b48a255c136b820cd593fc4e284b1144881da38 model_pp0_ep29_shard0.safetensors
 4151336576 5f5599a35f9f088480d247b82b1b3991c01cbde53525ac877e33de1714487edc model_pp0_ep30_shard0.safetensors
 4151336576 fbcd47f22badb1edb70f37c7088a3b106015454146f23ac23fdf6bc5d91745d3 model_pp0_ep31_shard0.safetensors
 4151336576 68d63a7e59b955940f3e5fee721a1cc072cea97f0adc52cb37b70a35ef3dcc67 model_pp0_ep32_shard0.safetensors
 4151337400 b2cb840f19f249c038f23b0f8a68ad9b04e48c5a4f0d1c55285f2ca1d3dbf015 model_pp0_ep33_shard0.safetensors
 4151337816 2cb7c5e0b597e16cd867bb0529019828f05363f7e33ff92b3fc892eb7436725d model_pp0_ep34_shard0.safetensors
 4151337816 dfa9ece9d5abe5548b7fd67f6e790818e90893efc5ec930fbb5877babddd1485 model_pp0_ep35_shard0.safetensors
 4151337816 91249ea0740ed8ae72e5b116c5819736f470c0e0bea7f54fa3e13fb75cb435e9 model_pp0_ep36_shard0.safetensors
 4151337816 d3e24b54883a5ed0a8185fcaf23c1479c17e9518ff4a3e0811ee2bfcacd6e70e model_pp0_ep37_shard0.safetensors
 4151337816 a9192363aaea70abdc3a03e82ad360426e31a7c32faf24a3e7c477282932cbe2 model_pp0_ep38_shard0.safetensors
 4151337816 6843ec8872bc8a7cd611f2263353629dda77997ecd4d993b27e28951a1520331 model_pp0_ep39_shard0.safetensors
 4151337816 f6d29d9a0fcc2913e416cf8c44992bdca7d8195f1580e222a9fbff847609c930 model_pp0_ep40_shard0.safetensors
 4151337816 d220d567b191ec7f1d50da71b9e7c8651c9a2e945e56006722f9b9c2728e3123 model_pp0_ep41_shard0.safetensors
 4151337816 cd207a8132857280d458148167349e62290437e8112b4fa9f48ed2428062bf7f model_pp0_ep42_shard0.safetensors
 4151337816 d047079d2aaffec141713ad9796fbc6c82af4030ff5901ffaf00c6c6744367a0 model_pp0_ep43_shard0.safetensors
 4151337816 55e2dec8a549dc8f5f2876b459a2af00e88fd1b47245d481a652a37a80b28f15 model_pp0_ep44_shard0.safetensors
 4151337816 6017bad79034510d171cf7acaf8bafc9c7bd4be60c02626724d69b9b16c46021 model_pp0_ep45_shard0.safetensors
 4151337816 245f0358c8f258e5381df7256786ec9dd26e0c2fce96a4b6a560e014c1d2f82d model_pp0_ep46_shard0.safetensors
 4151337816 6f98a831c7b985145d688228324ead4a20f86f29ec50f2f4269a2f3cd7117a82 model_pp0_ep47_shard0.safetensors
 4151337816 2b5755d95b93a7a80f3976de06721823f23e36e4b12ea6be30f5cd987f3614ba model_pp0_ep48_shard0.safetensors
 4151337816 0a54a726bb1546e61fed6fcc1d13c99e45c952acdf297cf4cf66e0ba9a181770 model_pp0_ep49_shard0.safetensors
 4151337816 2e3a8eece5f0d91b353077836ebcb1ec4d09156345e053efc56b49217972c7b8 model_pp0_ep50_shard0.safetensors
 4151337816 393738725c5a30e271a068fe21fa7f84f51b523fe00f7e56478592388d64c0f6 model_pp0_ep51_shard0.safetensors
 4151337816 328c8447d45a52eb65d6b5300c863a880c7bb38fb0d2e41edd6d3089a117eda9 model_pp0_ep52_shard0.safetensors
 4151337816 aace62146268bd298bbb4160e6f13a79bcc0667328d6899e7d3e68fb99387520 model_pp0_ep53_shard0.safetensors
 4151337816 c030c5dd1248373be28ec0ffb0ba72e10de9f451b6d4bf61cbf0362a1eb10a11 model_pp0_ep54_shard0.safetensors
 4151337816 372a1dc790faa6296c9c5ee258c62951ce9bb14209a4d249ecfad70439b44a14 model_pp0_ep55_shard0.safetensors
 4151337816 b94507e90c1ef39d31a587ac6314e56aa3820e79af6117b39faa4bf3a4269683 model_pp0_ep56_shard0.safetensors
 4151337816 f317149ac0ac3573e209bb1dba0327c50e3943f36ba22c3a5ec524d3ce8a85d4 model_pp0_ep57_shard0.safetensors
 4151337816 5d14b1efa101aae2520e232555a30cd89c9dd5e4cdfec92233ab758fd803278e model_pp0_ep58_shard0.safetensors
 4151337816 95e43b9f3a4d55f4909293c7ff50f0603f12f3c98c70be234bae4e02bc2f917e model_pp0_ep59_shard0.safetensors
 4151337816 1634e6c23b893e5f117465d72c1288a28668a1a36a3736aee1c9696316436c76 model_pp0_ep60_shard0.safetensors
 4151337816 b7336d380377e9c7bf559ee8136c91de8b1cfcbc6d3b941d40d917a76c406886 model_pp0_ep61_shard0.safetensors
 4151337816 9d51a2539aef5d2b6924cfc68da7b314ee3cbb9f17c4d68af59ed0d139e8b8fc model_pp0_ep62_shard0.safetensors
 4151337816 43cd3209a9783ad3be235acb2c8687ffa2a803895d72ee990e44be4304a05252 model_pp0_ep63_shard0.safetensors
 4151337816 80207bc4240810d9181b50cac36a8172bedd65f2544f1499fd45b7a8aa14dd0e model_pp0_ep64_shard0.safetensors
 4151337816 25b67300895ea17931a4d1271f7defc4f8ec1f2c07cd4ae10f847c158ea71345 model_pp0_ep65_shard0.safetensors
 4151337816 953777d906e24e2023df40b843dbfebf7d79b12d6cd69f4c79b9ae5cf6cc449d model_pp0_ep66_shard0.safetensors
 4151337816 92203f91538811e1e80fdb05228324cda21a46f09c4786bd190973bb085e1fa9 model_pp0_ep67_shard0.safetensors
 4151337816 3bdb2c292f9cc8d9fd12656c7c6864b7db7825a65c0d7ae1f319b57b0bcd5a1d model_pp0_ep68_shard0.safetensors
 4151337816 0d33f2b21b35de20be64ed8c90fb8433fad6a304cf37583397526753f8e59f21 model_pp0_ep69_shard0.safetensors
 4151337816 14db94064819e54aacb75daff1dcc25fb8fc324e4855c98930b83eb0d818d053 model_pp0_ep70_shard0.safetensors
 4151337816 d680a315854e7194a2f001f5221cb17f83a47af6b80466da801693c4f2842ff8 model_pp0_ep71_shard0.safetensors
 4151337816 d7e45c83608efa4106c60c1a31cb3db7acccce6e9e1222774701d78e870f4361 model_pp0_ep72_shard0.safetensors
 4151337816 36a19a06af82a002c901ff2fef722c806976f230826ca7baffba05004b6c7395 model_pp0_ep73_shard0.safetensors
 4151337816 485728009a43b1ca269db8ca459538aa2def1206234e2423e069fe9e074248c8 model_pp0_ep74_shard0.safetensors
 4151337816 54c1f2ce568d941e8659999f08b67c69121b48efad34df3248f2c197529e8fa5 model_pp0_ep75_shard0.safetensors
 4151337816 13fdf074bd99d274d8a211eb9cf877e4a0d5dd8e0a5d7628b79941a3d9f0d799 model_pp0_ep76_shard0.safetensors
 4151337816 7d21e5436d9273edf476486ad5bb91da8501a48be24c77ea485795dfc299f475 model_pp0_ep77_shard0.safetensors
 4151337816 462e84439f321759d4baa21f72a6bcdac59c2c7b310eea691f710d28f00e113c model_pp0_ep78_shard0.safetensors
 4151337816 fe82cba5169e003381b51a426d2e73c2e8d8db4236886646e2350307940124e1 model_pp0_ep79_shard0.safetensors
 4151337816 5e8102db99d7b8b4aa616b060176aa73facef1734261b6c625ae371acfea6e38 model_pp0_ep80_shard0.safetensors
 4151337816 6121c436085062bc11668514b83d17b19463ea1928a724ff08fb9d817955973a model_pp0_ep81_shard0.safetensors
 4151337816 facc722552eb79c8b6cb6b72bfb450417b550655b84e1a393cf363b395553b19 model_pp0_ep82_shard0.safetensors
 4151337816 ef024960b2810ff905366939fc20437b048731f6a31e7c26e574e681cbea3610 model_pp0_ep83_shard0.safetensors
 4151337816 945186a9047c09241e84a306594fdfe84bc73ed85dfae19dc1b75167a4608cf4 model_pp0_ep84_shard0.safetensors
 4151337816 c71846d5b5a3d33f6ec230bbe6b6600b553b401625efdc3eef1448794bf345df model_pp0_ep85_shard0.safetensors
 4151337816 d01073e4b10f57f09ccb92a051037637a81b0ec72b9d5962f2e45f5020807bfd model_pp0_ep86_shard0.safetensors
 4151337816 98cffd997fcaf8b43c6d93954cff4ce23783e3e5c111d23a2a7d70ac0549031d model_pp0_ep87_shard0.safetensors
 4151337816 253f92111c2615773d47234c21b038bffee22ad4a75e82d303ecf508105f9925 model_pp0_ep88_shard0.safetensors
 4151337816 463ae82378ec07effcfa6b179991171cbc623b106881206b08cefb3af7aea31f model_pp0_ep89_shard0.safetensors
 4151337816 663a527ce7b910481ca2f76d362fbe69620397ec1e75e7688a56472517dba5ed model_pp0_ep90_shard0.safetensors
 4151337816 30505f129bf93defcbe45d7d72985f0e229f9fa18b50acdc4bfaadd56b2fa516 model_pp0_ep91_shard0.safetensors
 4151337816 e1cf2487949f20bf528e4f0306e7881e80497ca8f3ff05efd7a017caeca591e6 model_pp0_ep92_shard0.safetensors
 4151337816 c90af4cab01ff8bf35ccf20e9b49a4d92bf7b834424eb05ab60774def8207b7f model_pp0_ep93_shard0.safetensors
 4151337816 2cff49450d675aaae65ee030e3ec418f8be8da99807fe7528a2e17dc0ce5d660 model_pp0_ep94_shard0.safetensors
 4151337816 77d5fa0383d205de51c1e6921d816523de3798e5f6aaa52fb886fb72633ba187 model_pp0_ep95_shard0.safetensors
 4151337816 c9378becaae1ca2cdf70ffad90d48eedac70dc6b3e3d07b718f532ce9d290471 model_pp0_ep96_shard0.safetensors
 4151337816 5b35962e5778a5afa7ce4cbcce0c66a09059d163bcb7ffa75b7ddfcd1c6efaa5 model_pp0_ep97_shard0.safetensors
 4151337816 3b1bc2348cbdce8e5ec6216df741d93d5faffbca970b5ff85a2a525aa29c2349 model_pp0_ep98_shard0.safetensors
 4151337816 dd2c6ca2e0ada068df72b3431e91a8f83d0397c3bead58c4183b8f471f34253e model_pp0_ep99_shard0.safetensors
 4151337816 47403b29d8849a72afc0591846545832f76128d8aae905a097805dc98cb3ff0a model_pp0_ep100_shard0.safetensors
 4151337816 45fb8bbbc1f92186b9c70b588800675c8cb75269f8c7242143a7697aa8c6fee8 model_pp0_ep101_shard0.safetensors
 4151337816 7db63a2f918ab314b36aa9e66d7bf05c395256cdbaf75691a30a88c88224c6ea model_pp0_ep102_shard0.safetensors
 4151337816 812c35bd8eda9b6aa97bed31b0cd5cf3bafcd1088fb83712a4733a206f9e929a model_pp0_ep103_shard0.safetensors
 4151337816 afb2cdf18078316b9217fed2c8e6b0b7360a31556c0af5e1f8ae0d0a4258adb6 model_pp0_ep104_shard0.safetensors
 4151337816 7cfe0e99ba9daf51008f2c2e83774240563d912bdb60e6662874728b738851ca model_pp0_ep105_shard0.safetensors
 4151337816 2476b54862aea74bba4979a1530cf6e604f4cfa52312fe2a02439837c5bfb9d5 model_pp0_ep106_shard0.safetensors
 4151337816 998e0c383b3e6d51b5ed63e807c202789f06f5e9731210266e24d2d119aa00d2 model_pp0_ep107_shard0.safetensors
 4151337816 5d24c1b87af2c649cf772bd5974d4ee81060b61e78a7943a64b1babcf377e690 model_pp0_ep108_shard0.safetensors
 4151337816 7a46b4a647d91de2dc5c06101eae335d395605a5de42908516e5fb0c7534b00f model_pp0_ep109_shard0.safetensors
 4151337816 22bde5b3769cc9f909f8970dce6f8a222340e699e93a3f2fdd61e3e3e1adb41b model_pp0_ep110_shard0.safetensors
 4151337816 e777a871c219a06d3248db90bd3fb0b64b7b57df7e0b86a9e9329bda0871acb5 model_pp0_ep111_shard0.safetensors
 4151337816 86ec11f215f91856b8c89b79ad548cafd9c2025eea834cbed2597f2e0d62e5b6 model_pp0_ep112_shard0.safetensors
 4151337816 79d80c98115df86c6cc209edbbc339171ad80dbae7690b0a46164985513cc69d model_pp0_ep113_shard0.safetensors
 4151337816 0ae9e102623b08289f64f8adce3a543eea60dd313f7d87aaf0f48cacdc26b279 model_pp0_ep114_shard0.safetensors
 4151337816 062678f2e6fe56e3272ba56c3e2e7504d46330e70af98af483763aa96033d6b6 model_pp0_ep115_shard0.safetensors
 4151337816 6a2903ea03b84dc07623df76b386b7dbaf8504da8f6635b08946a6903ced7292 model_pp0_ep116_shard0.safetensors
 4151337816 87a2dfe3c8ec663f2136bac6666a85f945b240fd1b42bf9d45eb2b2dede30db1 model_pp0_ep117_shard0.safetensors
 4151337816 2a723bfe7f43b4ee3575132afcd75cb48435388ce2475289df31d7dead4bd2d4 model_pp0_ep118_shard0.safetensors
 4151337816 c1cbc2af036a6f0cf6093259ac48b9b53be1602df33316fa0fcb452891375d8e model_pp0_ep119_shard0.safetensors
 4151337816 1a5927cdedb8577e7544f2dcd8d79c7d8152abf595408394b49fd8b08d3efd48 model_pp0_ep120_shard0.safetensors
 4151337816 e131992cd440a5daf84c26a5d15c74a7b08d7ca5e7b817a563212f432f74bbb3 model_pp0_ep121_shard0.safetensors
 4151337816 4fe86280f26bf4e2cdb277eaa86c9275730c5d410cbe25690ac496187065a1b7 model_pp0_ep122_shard0.safetensors
 4151337816 b4c96ee7b894bbd38603aa21181c84fc732387e22f42650b2ad10adbad57729b model_pp0_ep123_shard0.safetensors
 4151337816 3fb9ef76464bdfe56d42e75b3bd1f0dab99914a1bc5cba9e04cc2acea9e7d108 model_pp0_ep124_shard0.safetensors
 4151337816 e21ac89a15880585db4709353728fdef3626a81eb974bf49d4fe1500337dd770 model_pp0_ep125_shard0.safetensors
 4151337816 9337dd6c9c5139c17f3c8f5962d6589a56594b047df322e43d17fb95b336239f model_pp0_ep126_shard0.safetensors
 4151337816 b478fb7f61d7d8c10f2b5d4de383d0e610fe95284a7d6f8eb1dbf73ddf0130dc model_pp0_ep127_shard0.safetensors
"""
MIMO_SHARDS: Final = tuple(
    _upstream(path, int(size), sha256) for size, sha256, path in map(str.split, _SHARDS.strip().splitlines())
)
MIMO_PER_LAYER: Final = Variant(
    name="per-layer",
    repo=MIMO_REPO,
    revision=MIMO_REVISION,
    index=_upstream(
        "model.safetensors.index.json", 15_201_042, "e855ee9dd7ae748a6258b0725ca217d382a93561d17fc3dbf84d83a152deb54b"
    ),
    files=(
        *MIMO_SHARDS,
        _upstream(
            "dflash/dflash_draft_model.safetensors",
            5_536_639_384,
            "39208e3dd45285248c764b4af57dd240c19159d0afba798c217fde50e617a067",
            prefix="dflash.",
        ),
        UpstreamFile(
            path="dflash/mask_embedding.pt",
            size_bytes=13_978,
            sha256="436ad08853876f01b644128461a45925e21f3e3e93f34fe6c03f48cb071023e3",
            vector=PickledVector(
                tensor="dflash.mask_embedding",
                vector_key="embedding",
                id_key="mask_token_id",
                id_value=MIMO_V26_PRO_RL.drafter.mask_token_id,
                length=MIMO_V26_PRO_RL.hidden_size,
                dtype=torch.bfloat16,
            ),
        ),
    ),
    excluded=("visual.", "audio_encoder.", "speech_embeddings.", "model.mtp."),
    groups=(
        Group(pattern=re.compile(r"model\.embed_tokens\.weight$"), stem="embedding"),
        Group(pattern=re.compile(r"model\.layers\.(?P<layer>\d+)\."), stem="layer-{layer:03d}", model_layer=True),
        Group(pattern=re.compile(r"(?:model\.norm|lm_head)\.weight$"), stem="head"),
        Group(pattern=re.compile(r"dflash\.layers\.(?P<layer>\d+)\."), stem="dflash-layer-{layer}"),
        Group(pattern=re.compile(r"dflash\.(?:fc|hidden_norm)\.weight$"), stem="dflash-fusion"),
        Group(pattern=re.compile(r"dflash\.(?:norm\.weight|mask_embedding)$"), stem="dflash-tail"),
    ),
    part_bytes=SINGLE_PUT_BYTES,
)

VARIANTS: Final[Mapping[str, Variant]] = MappingProxyType({MIMO_V26_PRO_RL_ID: MIMO_PER_LAYER})


def variant_of(checkpoint: Checkpoint, variants: Mapping[str, Variant] = VARIANTS) -> Variant | None:
    """The variant a checkpoint record pins, by its repository, revision and variant name; None for a revision's own
    files. A record naming a variant no entry here writes is refused, since nothing could rebuild its files."""
    if checkpoint.variant is None:
        return None
    found = next(
        (
            variant
            for variant in variants.values()
            if (variant.repo, variant.revision, variant.name)
            == (checkpoint.repo, checkpoint.revision, checkpoint.variant)
        ),
        None,
    )
    if found is None:
        detail = f"{checkpoint.repo} at {checkpoint.revision} pins a variant no entry writes, {checkpoint.variant!r}"
        raise RepackageError(detail)
    return found
