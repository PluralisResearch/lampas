"""The SHA-256 of each file the E2E-1 workload's pinned build writes, by model folder and file name. The build and its
command are `e2e_workload`'s, and it holds every file it writes to its pin here before writing any.
"""

from collections.abc import Mapping
from typing import Final

# why: a manifest names the models built together, so none is pinned
BUILT: Final[Mapping[str, Mapping[str, str]]] = {
    "deepseek-ai--DeepSeek-V4-Flash-0731": {
        "e2e-1.jsonl": "fcf87791c1bf049f2bfcda600be935a94cb3c82b39fccd94d6e48f03569ca269",
        "calibration.jsonl": "30c87d6c7d89be9ee95690417004be403d6229efc28c0f1eaf4ca249f119a2a5",
        "diagnostics.jsonl": "d8b448bfc0d36c72bc578101e32ac03cf64bab81b97b74e3b0c9bb1b6dd87dea",
        "long.jsonl": "7907b330eb8fd6c8f40d7224187f581d609c50d3b71ecba2e4ea054c1395865a",
        "ttft.jsonl": "9c3062cc545ca24cc059dd8f2146cffd4c692ce11df7548c86216455a215a9a9",
    },
    "qwen3.8-27b": {
        "e2e-1.jsonl": "08f1cbd93ee59435da40d6e5c6c627172f6168d92ce5b0ef686b302aaf825d9c",
        "calibration.jsonl": "b5374494cc1546803e418e79f9a363768f99d9fcf8793ebb36aafafbb84d759c",
        "diagnostics.jsonl": "001676978656ea4ea33c86bd01b1d062044336e06db6de233b3c9a3ab9295f8c",
        "long.jsonl": "bb447cb2771fbd2538a9e2d747634361ba8aa47b2e19abd4dad93456dff2eeee",
        "ttft.jsonl": "be3d8841bce869ad7f84111d300c0083e25879cbc4b668ec44ee999f020c87e5",
    },
    "mimo-v2.6-pro-rl": {
        "e2e-1.jsonl": "74d7e563b902c1eb2b505af0626a3523ecb1be71d2d02ca26dc3b92a65d3287f",
        "calibration.jsonl": "a7e4ec34ab4d479feee452aca53fff2059ee4b903adb6ec0ed9aa6ec0ae1959a",
        "diagnostics.jsonl": "65d0a75bedc149a27b00f3853b86fc95ceba8a1cf5284194f1f4450ac2bba581",
        "long.jsonl": "167fc56130aa0fabd58059d7ae816153957264dbdbfbd5cc4b9ef71d505736c0",
        "ttft.jsonl": "297841319392a01f54a30c5c48a3dd1372cce1f1c6fa85a6ef76fff8f467015f",
    },
}
