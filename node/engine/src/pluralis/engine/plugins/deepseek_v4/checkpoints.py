"""The checkpoints the DeepSeek V4 plugin loads, each pinned to one revision of its Hugging Face repository.

A record names the repository, the revision's commit and every file a stage may read, the coordinator's tokenizer
among them, with its size in bytes and its SHA-256. A shard's are as the revision's tree lists them, since a shard's
LFS object id is the SHA-256 of its bytes, and the index's and the tokenizer's SHA-256 are those of copies whose git
blob ids equal the ones the tree lists. The records are source
files of the engine package, which the engine build hashes (`config.ENGINE_BUILD`), so the build that every stage of a
ring must run names the weights its stages load, and the loader refuses any file whose bytes differ from its pin. Left
out: the revisions' other files, which no stage reads.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID, PRO_0813_ID

# why: V4 Flash 0731 and V4 Pro 0813 shard their checkpoints this way, one layer to a file
INDEX_NAME: Final = "model.safetensors.index.json"
# why: the tokenizer file of a Hugging Face revision, in the tokenizers library's format
TOKENIZER_NAME: Final = "tokenizer.json"


def _shard(name: str, size_bytes: int, sha256: str) -> PinnedFile:
    return PinnedFile(name=name, size_bytes=size_bytes, sha256=sha256)


# why: the tokenizer.json of V4 Flash 0731 and V4 Pro 0813 at their pinned revisions, whose git blob id,
# 628e3364caad11bdf9e67cea06eae7878122811d, both revisions' trees list
_TOKENIZER: Final = PinnedFile(
    name=TOKENIZER_NAME,
    size_bytes=6_367_146,
    sha256="8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
)
# why: deepseek-ai/DeepSeek-V4-Flash-0731 at the revision whose `inference/` files the test kit vendors, 48 shards of
# 166,886,535,336 bytes in all
FLASH_0731: Final = Checkpoint(
    repo=FLASH_0731_ID,
    revision="7872f01b1d1fe23eabc4c98b48bffcef5a386062",
    index=PinnedFile(
        name=INDEX_NAME,
        size_bytes=5_602_871,
        sha256="98efab455cf08dfbbbaaba6f570e1bf10bf927d2b4c3c453a59c2f6f0e3be92b",
    ),
    shards=(
        _shard(
            "model-00001-of-00048.safetensors",
            1_059_061_856,
            "f3668ba4cccf1ca6a7eb84e888fb92c1cdc7204d472ba9db771e6fd3abf6b874",
        ),
        _shard(
            "model-00002-of-00048.safetensors",
            3_566_321_192,
            "77b26c939a0e25b3113c8d6bb04e1901a748bd4a7d2589e3bfdaabdf1e9bba14",
        ),
        _shard(
            "model-00003-of-00048.safetensors",
            3_566_321_192,
            "412abf4c906faadc221ef0cb50f90fe20bde8454a08ad4dc2364b6b79e7fda5c",
        ),
        _shard(
            "model-00004-of-00048.safetensors",
            3_596_229_272,
            "9610f56bc587fb0ff9a8b68a60299482ee8c433fe5b5587e4257aca98add4a2e",
        ),
        _shard(
            "model-00005-of-00048.safetensors",
            3_568_768_976,
            "f87a5ac7b8becc31f9c3169afd3a6f33fb82b4af9e21022e3755a10bc28f0180",
        ),
        _shard(
            "model-00006-of-00048.safetensors",
            3_590_024_776,
            "4a4f3764e3fc772b9fba67f0a44ef68e18f178b6f00faa80b75db549e51894cd",
        ),
        _shard(
            "model-00007-of-00048.safetensors",
            3_568_768_976,
            "df81bb80e27a689e01fa579eebd6499f86e0b6105f7fea18961aa5eebbbee9bc",
        ),
        _shard(
            "model-00008-of-00048.safetensors",
            3_590_024_776,
            "224968d2b27f8669365ec08657a768dfec40da0585f85f302a31495931f6a526",
        ),
        _shard(
            "model-00009-of-00048.safetensors",
            3_568_768_976,
            "04d69ef1071fff8721c62968c200a5583122b59b015e9ef9b2978bfed271b2b7",
        ),
        _shard(
            "model-00010-of-00048.safetensors",
            3_590_024_776,
            "627145f4ebeb1cc3f5bdd03416b8cb7370b3c96974853cbeb8e5516ad5713e49",
        ),
        _shard(
            "model-00011-of-00048.safetensors",
            3_568_768_976,
            "e4b8e601dcbebe902e0102e7b098b670a121cb8b9564dd719fc41d782c8416e0",
        ),
        _shard(
            "model-00012-of-00048.safetensors",
            3_590_026_352,
            "64ed4e5f6126ba029c462c9d5fca0fc907c5f855b4ba01194d79560f6db16e42",
        ),
        _shard(
            "model-00013-of-00048.safetensors",
            3_568_770_544,
            "8dfe199d07c07ddd141c2c0136a2237f1161250a1a03ebe8deaabac93440da1d",
        ),
        _shard(
            "model-00014-of-00048.safetensors",
            3_590_026_352,
            "45db2f540f825f92453c50335e49aede58cca56bc578d1787c12a0fbca6593e5",
        ),
        _shard(
            "model-00015-of-00048.safetensors",
            3_568_770_544,
            "5810381a0f05b7381c002d299ed6ac19e42eba8070dd17e2703546944d84f292",
        ),
        _shard(
            "model-00016-of-00048.safetensors",
            3_590_026_352,
            "e0530b7024771b0ce2df9b40bcc2232578f3300178487ec216863b0b2835617b",
        ),
        _shard(
            "model-00017-of-00048.safetensors",
            3_568_770_544,
            "ed11130247118b185ade893c0109bad896dd394cb1e066ce4fce044176261d94",
        ),
        _shard(
            "model-00018-of-00048.safetensors",
            3_590_026_352,
            "e393fea96da2a3414ef089354fc32e1c8891954de40958c84d2c2ecf80365b25",
        ),
        _shard(
            "model-00019-of-00048.safetensors",
            3_568_770_544,
            "a74ca4d3e8e82ce20c458bb8b1900110b753793ad4c58d08f38995f719c616f7",
        ),
        _shard(
            "model-00020-of-00048.safetensors",
            3_590_026_352,
            "9f556769926e60309e8defe45ab59fc8b26ae460d30c190cd746a3d78c11e2c2",
        ),
        _shard(
            "model-00021-of-00048.safetensors",
            3_568_770_544,
            "1671cce7f90d781f796b5ca6bf32dd1aeb740abcb2735e41ffd28f62485ce005",
        ),
        _shard(
            "model-00022-of-00048.safetensors",
            3_590_026_352,
            "decd67a4bd97a75fa36861d2ad3067afeefa6a04a20da997fe6c19f171e70132",
        ),
        _shard(
            "model-00023-of-00048.safetensors",
            3_568_770_544,
            "c61a3e179cdbee19bfb8cbc4e111928ce2f1e1f0f4729d7c0cd5634354a4689d",
        ),
        _shard(
            "model-00024-of-00048.safetensors",
            3_590_026_352,
            "fc27aeb4233534f6f7781dcfe57127a3908ae10fc025c5d86dc0682057f8b2fe",
        ),
        _shard(
            "model-00025-of-00048.safetensors",
            3_568_770_544,
            "a66b6b8d5821b68f5b511e4f91e12025cd07d0fa6d0b71e722d825a2d6d878ca",
        ),
        _shard(
            "model-00026-of-00048.safetensors",
            3_590_026_352,
            "657b89314fbaf6eee4acce24b3baf7e5fd2c5986a96ad85b08d90539cde869fe",
        ),
        _shard(
            "model-00027-of-00048.safetensors",
            3_568_770_544,
            "fb01f21a0da0446b0bdf25a127ab19a6b06006acd8735f06a9ebfe34423fd7f5",
        ),
        _shard(
            "model-00028-of-00048.safetensors",
            3_590_026_352,
            "b2fd5cbbb639f16e673bc484e5cca16b52a58bf2ab4bd62592e0c5408712ad7c",
        ),
        _shard(
            "model-00029-of-00048.safetensors",
            3_568_770_544,
            "9ec2fdf900275daeac0980490c5c731cc7868b151ce1de5698f48418de4fa5f0",
        ),
        _shard(
            "model-00030-of-00048.safetensors",
            3_590_026_352,
            "9ed3c317bf967d32133ad3a068ee4c56aae9784bc8b7da694482437f37dc1782",
        ),
        _shard(
            "model-00031-of-00048.safetensors",
            3_568_770_544,
            "d5078c3fca3e6370043606ead7856e0b8fe67a9aab52c415769f29934c4d7f5d",
        ),
        _shard(
            "model-00032-of-00048.safetensors",
            3_590_026_352,
            "163653848f002718d3deaa6ce48885483fc1f2e12e50e44a47477c73ccd91393",
        ),
        _shard(
            "model-00033-of-00048.safetensors",
            3_568_770_544,
            "f2cffd43f2a5f491f4691f8694e6bc08239158e143ae7063dc04f0eb0259214a",
        ),
        _shard(
            "model-00034-of-00048.safetensors",
            3_590_026_352,
            "0f94945121474cfdb6a9ab175914d3811ffbf08e6cc54082e14e473c755d18d8",
        ),
        _shard(
            "model-00035-of-00048.safetensors",
            3_568_770_544,
            "9cb6a316989f7c7385e3ec2bd42ffe766ee126c70ef3466742849982ee1b0f0f",
        ),
        _shard(
            "model-00036-of-00048.safetensors",
            3_590_026_352,
            "7e6761421fe944c2143eb897b983085891b421c148c6c17fb5cd8eaa9bdaa497",
        ),
        _shard(
            "model-00037-of-00048.safetensors",
            3_568_770_544,
            "a59d662f1143596d56c452a1230b717ce43edf678207398c573a2503b0f72c91",
        ),
        _shard(
            "model-00038-of-00048.safetensors",
            3_590_026_352,
            "137fa617a74ba8e73fd76bb1010c7a85d791aaa150006cb66faa04a83e9e730f",
        ),
        _shard(
            "model-00039-of-00048.safetensors",
            3_568_770_544,
            "a29af1aa519d7ce726235ea2c2b38146d756290cda7a82d90c4d4438155b53e4",
        ),
        _shard(
            "model-00040-of-00048.safetensors",
            3_590_026_352,
            "8bc93d8a7d1987dc86b14e22b1d8f42ec31da92c56edd9f312daf43f33a6a206",
        ),
        _shard(
            "model-00041-of-00048.safetensors",
            3_568_770_544,
            "fd312e7fdd6cb5796df356a7f0314f124851dc149991e9fb02c5bed45cc4ba05",
        ),
        _shard(
            "model-00042-of-00048.safetensors",
            3_590_026_352,
            "4d19bf368083c9a183cb0849f316ec17b62f859ca824c0586e779657efb6e6a6",
        ),
        _shard(
            "model-00043-of-00048.safetensors",
            3_568_770_544,
            "b7103842ceb70848f9804f55c193d6a57f43174a587cba42b61b5c1bc4e1303d",
        ),
        _shard(
            "model-00044-of-00048.safetensors",
            3_590_026_352,
            "422d3889fa20c238b7f97464c14df0bcf3328f189c294f41a3a334421dc560c7",
        ),
        _shard(
            "model-00045-of-00048.safetensors",
            1_059_332_516,
            "a5be6aed7b84fc87ec42b5d24ba0b0d67f253a3906fcd99c13f4f7be5958fc00",
        ),
        _shard(
            "model-00046-of-00048.safetensors",
            3_610_455_184,
            "5db924ca907e0d93acd975bd5079c3662717f9ac709f23d079bd8f816d29d9dd",
        ),
        _shard(
            "model-00047-of-00048.safetensors",
            3_560_111_960,
            "62816173f9f6e136b20b48e3b6f16613ac9ea02b5603f636928b253244a548bd",
        ),
        _shard(
            "model-00048-of-00048.safetensors",
            3_692_775_244,
            "cc43742bd24ae6bcdea343a91442f6f66aed2cfebcc6b235470204851ce2f8a9",
        ),
    ),
    tokenizer=_TOKENIZER,
)

# why: V4 Pro 0813's shards in their files' order, model-00001-of-00066.safetensors first, each as its size in bytes
# and its SHA-256, the LFS object id the revision's tree lists
_PRO_0813_SHARDS: Final = (
    (1_853_358_176, "74ff60e304294ef4482341d941dafcd0143e49fd3d4569f283b1e9020301c947"),
    (13_874_726_024, "d7be184a5582a5a5a7b430c92572996ed8e43f2fe340f96b63a8dcd74ca3e52a"),
    (13_874_726_024, "fc9291c02445cdb028315258f3bd9a65e336ebcfc45b74a5e0c78907b9ad7b47"),
    (13_910_006_752, "6f2c6511e5cc9d611be87963ab95519ab38a565abba48c813dccac2208bc655b"),
    (13_868_522_072, "453aeaf23b4c74f3b0429dc57c970620ff191c34957042aef63cc77511b2420e"),
    (13_903_802_792, "9a1ea3ba51ace10663273f06d4913d72b003eeb657562f7ecec9cff4932f4026"),
    (13_868_522_072, "1ac789c43cbfb74bf42ea06689cdc5bf1d609c74388f2a5bfbc700bae42255ce"),
    (13_903_802_792, "b2e31dda0b244aca5ea1afb3e88541800dfeb3db6f135c1dc4fe9f75a3cde5a1"),
    (13_868_522_072, "b2efb301a7e2eb7d5e186a336b30e55fe1df3d55f00490de8786fe05ded528ed"),
    (13_903_802_792, "9f0d7228d9f90fb7f22b0dc357f736bdcb3918dad0133eb4377635f74ecdd6c6"),
    (13_868_522_072, "9ff42cf9b6411918c85c4a99def2349c925024225abd900771d770fcbaf60dd7"),
    (13_903_805_136, "c50346bb61a3999c4bbc1e16c683ea6ae01d7bafe1ccccc534ede8b472e1bbe1"),
    (13_868_524_408, "e4fd1c5c65e0afd377687baeb5e9dce2774ef32198ad636ed69a82d073164942"),
    (13_903_805_136, "a72fd0426270fd0fe15340363b212421dee09564f51b76a9f19d43778ee3aadc"),
    (13_868_524_408, "ca601d33d249d8f4adcf30f66dd9cc2f38ff67f6ccfdce5661d8f7efe71fd994"),
    (13_903_805_136, "f3ce6de8fbb5a4f59cd48eff77dacdabf39aff57cc43205c83565cfd7b3f113d"),
    (13_868_524_408, "4af598f3672ab3dc55d063cfdc70227e879a8b593e3df53c5a60eacfaa06fd3b"),
    (13_903_805_136, "0313cffc575c291b3359d971d9f0af6f8edb3a9ed5cf7f397550c034bb1be442"),
    (13_868_524_408, "5ea603dbdab66ac815cff59e034b32f478754937c0425190a24e8d87c2895925"),
    (13_903_805_136, "c3bb54f871d845254e24da6ad8816bde744e7f22d0ce2802a14cb59c35287453"),
    (13_868_524_408, "516167a84b4b00313b7629139b3239af823caf622fc9ddd4c754a52aa74f15a4"),
    (13_903_805_136, "df3975926bf3b11a637b24c346ab55ac28386d83498b41614a2c3070484093ad"),
    (13_868_524_408, "e444e6d515480491b1fe64894d6185de170fb7987ce17e625f604d9e41ed639c"),
    (13_903_805_136, "8690577cde635753a2a26f083aaa51af5dadee69d65d881bd1825aa46546d0e0"),
    (13_868_524_408, "170edd2db317919af964fd08a719e381eb381d8bf62015d9a490e484d586cfb3"),
    (13_903_805_136, "b3dcaa3372a42fc5a38e83a41d994647e4c35c8f259753c61b832cd4d82a94a8"),
    (13_868_524_408, "50d385e1e247b309cc75914305e92f433fa0f6dc6ece895233bf9b3e713e3311"),
    (13_903_805_136, "0449120425ee09db79420cb62e8a8f1aaad3ffeb623382f93355aadc0dd0f47f"),
    (13_868_524_408, "37e8b8bcb4392adee55bc480059f10f842017fa9d1b179dd62ecdcdcacdb5027"),
    (13_903_805_136, "f9bc11eef0b48e10d639b97f7d4df5cd521f79eb4765a53d6e9809f8e2dd3bdc"),
    (13_868_524_408, "f115720429d749d20ab6f01c7af2b168728b3eabd703d399de1d304855cd13b1"),
    (13_903_805_136, "7ac9402f531e2bf93ef9465a0e44a516f39ae58defdfb6ed667a608c40c40b62"),
    (13_868_524_408, "dcb6e9370ec5bd283af59601447cbe8b9cae5297f9a4d746ebb7a89eb1e8b4ca"),
    (13_903_805_136, "607f907a970aebb2fb5020955058f8bfd6bbfbf48334d597ad3e228fe43f66f4"),
    (13_868_524_408, "ca4454ca96c52f4601cc375c7c41eb60921c54d99bc3fb2e1dc904c565b37d03"),
    (13_903_805_136, "4ac44a65a92d0fda841f162e5c02343a079fdcdc48ef4f4afb5c30d6f984e910"),
    (13_868_524_408, "6aad5ecd60cdbe6c8dca6bafa2aa776d748abc0b079c7f7c1984caf66747ef4b"),
    (13_903_805_136, "b8e9376eeba09924844494a471b560b5ea53cf12bb78a1fbd17abd54760834b6"),
    (13_868_524_408, "5182b6d508d4a5ba0ddfaecf6b9e35b69a54c369fed3e9f83521581fcbdb0d2a"),
    (13_903_805_136, "dc91a11234ee0673db36daa759109ea5f42d1f54df256a7e48df2afab2fef017"),
    (13_868_524_408, "1b446abc23a035807e6b55a195503daabb02e752fa424fbfe8f0530a944ce17d"),
    (13_903_805_136, "5ec38fcfe3901cb3bc5b809d336c09f213d2e52cc5b80fde484becad16a117b1"),
    (13_868_524_408, "a9279341f553af43e9ea63b06a0c61e2f6edd5ee224c3f228df2d3f5c62b5c01"),
    (13_903_805_136, "ef67de8c818bc60d2d5b4aa652ee01afbea5fb2188f659bba6fc86af45ba00ba"),
    (13_868_524_408, "5830f22254b598bf9a0f336bacd233791421d02e7d110db00c1872d5d9afa8be"),
    (13_903_805_136, "22ae4fcc55b976724da9bd072096de540760f1eec3cff785e87621fd2d7060a4"),
    (13_868_524_408, "30890437fc59315e6fa08fa8f045df3225fde77b15f586e0da5020d43f9fd4e9"),
    (13_903_805_136, "877e6060d9c190230583ec56ce923a0b7f6c696f020fe3a9ab95fda0914e99b2"),
    (13_868_524_408, "0527cff3c52ce82191e437b1ca8b858e1d3bbec6ed5ef52aac013cd2e6a85bee"),
    (13_903_805_136, "52a94fd51d93b5e35e50ff431bce848292211b8528c6afeed4a6f0d34e23cce8"),
    (13_868_524_408, "50044649fa7dd1c896c59ddbf633ca4557da50117bee8b0785956bdec3a72c85"),
    (13_903_805_136, "086f263f3f493892fae50c2df53c53709125bd9a9cb040b52fc6a2b9dc975cd6"),
    (13_868_524_408, "5e0264fd0c71e6174b023dc7d8180a491d3c5eac712ced8b213a73a83d003c1f"),
    (13_903_805_136, "3f3adcbb18eae86cdc3195596a7236de204540fe508a1a3e5130deb5bfcb9362"),
    (13_868_524_408, "5d4ab723dfabfa1a81f313ba8f3d53b46c32c49430ccfc0bbcced153adf098c1"),
    (13_903_805_136, "409be8499d635bcbcd8663b58f0c2ec3c85b95753c0254b76af38f3688cfacb3"),
    (13_868_524_408, "75146b06c0eb8879747a12d620fd44cc455051103c7b0a1a43fbcb0e61014d42"),
    (13_903_805_136, "c3bbbde96d32b9c0ded912bce5015febb6ead1dc07d5be775a7a47e1920a3e28"),
    (13_868_524_408, "2f5b62cd3111a031abc51cad6bc37b1b1e65131aa8e3540b05d5a4d0f288461a"),
    (13_903_805_136, "0e4ac232d19396cf880db67d45c56a8164c17f2c2236ee4b53737047f2e38ead"),
    (13_868_524_408, "dc3ef841f6278ce45a4c21b62fe91f257fee1cd0dec99e19e98d75f45f266c94"),
    (13_903_805_136, "c8d8ecc7bc03fcd84752f0f2e16de3be28202e79f3632c4753295257ab02bd6d"),
    (1_853_831_588, "56193a52a6fcc87629c7ca2f1d110140aa1e9a0cf49be5d21580f580a8e9cfc3"),
    (14_007_736_096, "3869820fbd71ae92aa33de8fcf82b39b4535cf16a707ea640d5dacf5a5389103"),
    (13_853_571_360, "09268dadf4bbe5e8c8d5b79ea645eb82b76e72c1e4ac9a63fa1bad07fd7f3ce7"),
    (14_118_826_460, "40d4bf1620bd8397381cc3e75face996e3aa3cb5c928459ae31e79c1bdb30b63"),
)

# why: deepseek-ai/DeepSeek-V4-Pro-0813 at the pinned revision, 66 shards of 892,744,322,880 bytes in all: the
# embedding, one file a layer, the output head with the final norm and the stream collapse, and one file a DSpark
# block; the index's SHA-256 is its LFS object id, as the revision's tree lists it
PRO_0813: Final = Checkpoint(
    repo=PRO_0813_ID,
    revision="72e1d3230f6c080a530b0a1d46f8eb4602340597",
    index=PinnedFile(
        name=INDEX_NAME,
        size_bytes=11_651_606,
        sha256="2de2ac1e43134f8b03bf6156067715b7c3c73b1a507329e606023c601a56d30a",
    ),
    shards=tuple(
        _shard(f"model-{number:05d}-of-{len(_PRO_0813_SHARDS):05d}.safetensors", size_bytes, sha256)
        for number, (size_bytes, sha256) in enumerate(_PRO_0813_SHARDS, start=1)
    ),
    tokenizer=_TOKENIZER,
)

CHECKPOINTS: Final[Mapping[str, Checkpoint]] = MappingProxyType({FLASH_0731_ID: FLASH_0731, PRO_0813_ID: PRO_0813})
# why: the licence each pinned repository's model card names at its pinned revision, as its front matter spells it
# (`license: mit` on V4 Flash 0731's card at 7872f01b and on V4 Pro 0813's at 72e1d323), which the weights manifest
# records
LICENCES: Final[Mapping[str, str]] = MappingProxyType({FLASH_0731.repo: "mit", PRO_0813.repo: "mit"})
# why: the SHA-256 of each pinned checkpoint's weights manifest in the weights store, by model id, as the publish
# printed it; a fetch from the store uses a manifest only when its bytes have this digest, and a model with none here
# is fetched from its Hugging Face repository alone
MANIFESTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        # why: V4 Flash 0731's manifest at 64 MiB chunks, deepseek-ai/DeepSeek-V4-Flash-0731/7872f01b.../manifest.json
        # in the store, beside its files, 190,821 bytes, built from the 49 pinned files and published with them
        FLASH_0731_ID: "87c0868db5b178dbc653793e697e9f8caf24b5fd16a5df64df83bad665e781a9",
        # why: V4 Pro 0813's manifest at 64 MiB chunks, deepseek-ai/DeepSeek-V4-Pro-0813/72e1d323.../manifest.json in
        # the store, beside its files, 923,870 bytes, built from the 67 pinned files and published with them
        PRO_0813_ID: "68362a8f7caa0b59c0a72df0dcc8712b4aa2f804e287e5cbea24380e6b255b2e",
    }
)
# why: the files of each fitted activation codec state, by model id (`config.CODECS`), each pinned as its fit's
# `.sha256_cache.json` lists it, whose digests its `fit_manifest.json` lists too. V4 Pro 0813's is the codec team's
# agent fit at actcomp b92c6ee over 200,000 tokens of the agent corpus, at cuts 4 to 58 of this revision, 72e1d323:
# each cut's basis, anchor map and means (`b<layer>.pt`) and the embedding table every cut's anchor reads
CODEC_STATES: Final[Mapping[str, tuple[PinnedFile, ...]]] = MappingProxyType(
    {
        PRO_0813_ID: (
            _shard("b4.pt", 2_055_469_315, "6c7031135f4d6a3548077c07993b7788789d7a6398b23c58a30f251365c6db42"),
            _shard("b10.pt", 2_055_469_326, "ac1f9150e7d31e6199ba9c954d9a01d1fdbaa0acf1acb27aa76fcad6cdf7b825"),
            _shard("b16.pt", 2_055_469_326, "6c129b607c6e59918c3e4d252982b54bb4c81ffb4ba21dc2e6a1d2eee3e668f8"),
            _shard("b22.pt", 2_055_469_326, "85df11e27f9ca17ff79c6becbd7c967cfb48af450868f5bb11920fb59c386452"),
            _shard("b28.pt", 2_055_469_326, "d97cef264a99ef9e72eb74e93eace62d1cbc6009ba5b729f71cf802f8f708dc8"),
            _shard("b34.pt", 2_055_469_326, "607ce38594601667fc67f744d828d988c7af7adddf823b98fb93e5581b24df6d"),
            _shard("b40.pt", 2_055_469_326, "c407cdb80dd43458c2ba73606da166be2bf87f2919096d234b87f64d93e934e9"),
            _shard("b46.pt", 2_055_469_326, "f34eed8820d0f24dee40dfde1f318eb429cade3357513027bcdc0926b8f50ea4"),
            _shard("b52.pt", 2_055_469_326, "3f64ee2e8f24698487b3b6444e71e5d03e15d096b60d26cd056b518a5428ace5"),
            _shard("b58.pt", 2_055_469_326, "d9eef20cf5fd5669742097f25058afd462a720f8cd5dc5a865e8fab3d15e0e39"),
            _shard("dsv4_embed.pt", 1_853_359_678, "796ec31bd811a59e2720b5f93e8b715718ac929895b31a8c792a4c20bea9f0c2"),
        ),
    }
)
