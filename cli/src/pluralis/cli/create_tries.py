"""How many offers a vast rental tries when the provider refuses a create for its offer alone."""

from typing import Final

# why: the creates one rental sends at most, each on the next offer the rule passes on a host not yet tried, after a
# create the provider refused for its offer alone and the listing showed made nothing (`vast.create`) or after a box
# whose CPU lacked avx512_bf16 was destroyed, and none once the rental's deadline has passed. A refused create makes
# no box and bills nothing; an unfit box bills its minutes from its create to its destroy, before any setup. Three
# tries pass two refusing hosts or unfit boxes in a row
CREATE_TRIES: Final = 3
