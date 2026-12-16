"""Where a vast listing's place sits, and the round trip two places model.

A listing names its place as `<name>, <ISO 3166-1 code>`, the name a US state or a Canadian province for those two
countries and the country's own name otherwise (`Texas, US`, `Czechia, CZ`). Each country, state and province sits at
the city of its largest internet exchange, its capital where no other city clearly leads (Frankfurt for Germany,
Ashburn for Virginia); a listing that names no state or province (`, CA`) or a code no table holds has no place, so the
plan leaves its offer out and counts it. Coordinates carry two decimals, about a km. The great-circle distance between
two places (`km`) is what the placement history's line prices a pair it measured nothing of by (`history.rtt_ms`).
"""

import math
import unicodedata
from dataclasses import dataclass
from typing import Final

# units: km, the mean Earth radius the great-circle distance takes
EARTH_KM: Final = 6371.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Place:
    """A place a box sits at: its name in the user's words (a listing's state, province or country), the city it is
    put at and that city's latitude and longitude in degrees."""

    name: str
    city: str
    latitude: float
    longitude: float


def normal(text: str) -> str:
    """`text` with its accents dropped and its case folded, so `Québec` and `Quebec` name one province."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).casefold().strip()


def _table(rows: str) -> dict[str, tuple[str, float, float]]:
    """A table's rows, each `<key>|<city>|<latitude>|<longitude>`, by its key as `normal` gives it."""
    table: dict[str, tuple[str, float, float]] = {}
    for row in rows.strip().splitlines():
        key, city, latitude, longitude = row.split("|")
        table[normal(key)] = (city, float(latitude), float(longitude))
    return table


# why: every ISO 3166-1 country but the two whose listings name a province, by code, with Kosovo's user-assigned XK
COUNTRIES: Final = _table("""
AD|Andorra la Vella|42.51|1.52
AE|Dubai|25.20|55.27
AF|Kabul|34.53|69.17
AG|St. John's|17.12|-61.85
AI|The Valley|18.22|-63.06
AL|Tirana|41.33|19.82
AM|Yerevan|40.18|44.51
AO|Luanda|-8.84|13.23
AQ|McMurdo Station|-77.85|166.67
AR|Buenos Aires|-34.60|-58.38
AS|Pago Pago|-14.28|-170.70
AT|Vienna|48.21|16.37
AU|Sydney|-33.87|151.21
AW|Oranjestad|12.52|-70.03
AX|Mariehamn|60.10|19.94
AZ|Baku|40.41|49.87
BA|Sarajevo|43.86|18.41
BB|Bridgetown|13.10|-59.62
BD|Dhaka|23.81|90.41
BE|Brussels|50.85|4.35
BF|Ouagadougou|12.37|-1.52
BG|Sofia|42.70|23.32
BH|Manama|26.23|50.59
BI|Bujumbura|-3.38|29.36
BJ|Cotonou|6.37|2.39
BL|Gustavia|17.90|-62.85
BM|Hamilton|32.29|-64.78
BN|Bandar Seri Begawan|4.90|114.94
BO|La Paz|-16.50|-68.15
BQ|Kralendijk|12.15|-68.27
BR|São Paulo|-23.55|-46.63
BS|Nassau|25.05|-77.35
BT|Thimphu|27.47|89.64
BV|Bouvet Island|-54.42|3.36
BW|Gaborone|-24.65|25.91
BY|Minsk|53.90|27.56
BZ|Belize City|17.50|-88.20
CC|West Island|-12.19|96.83
CD|Kinshasa|-4.44|15.27
CF|Bangui|4.39|18.56
CG|Brazzaville|-4.27|15.28
CH|Zurich|47.38|8.54
CI|Abidjan|5.36|-4.01
CK|Avarua|-21.21|-159.78
CL|Santiago|-33.45|-70.67
CM|Douala|4.05|9.77
CN|Shanghai|31.23|121.47
CO|Bogotá|4.71|-74.07
CR|San José|9.93|-84.08
CU|Havana|23.11|-82.37
CV|Praia|14.93|-23.51
CW|Willemstad|12.11|-68.93
CX|Flying Fish Cove|-10.42|105.68
CY|Nicosia|35.19|33.38
CZ|Prague|50.08|14.44
DE|Frankfurt|50.11|8.68
DJ|Djibouti|11.59|43.15
DK|Copenhagen|55.68|12.57
DM|Roseau|15.30|-61.39
DO|Santo Domingo|18.49|-69.93
DZ|Algiers|36.75|3.06
EC|Quito|-0.18|-78.47
EE|Tallinn|59.44|24.75
EG|Cairo|30.04|31.24
EH|Laayoune|27.15|-13.20
ER|Asmara|15.32|38.93
ES|Madrid|40.42|-3.70
ET|Addis Ababa|9.03|38.74
FI|Helsinki|60.17|24.94
FJ|Suva|-18.14|178.44
FK|Stanley|-51.70|-57.85
FM|Palikir|6.92|158.16
FO|Tórshavn|62.01|-6.77
FR|Paris|48.86|2.35
GA|Libreville|0.42|9.47
GB|London|51.51|-0.13
GD|St. George's|12.06|-61.75
GE|Tbilisi|41.72|44.79
GF|Cayenne|4.92|-52.33
GG|St. Peter Port|49.46|-2.54
GH|Accra|5.60|-0.19
GI|Gibraltar|36.14|-5.35
GL|Nuuk|64.18|-51.72
GM|Banjul|13.45|-16.58
GN|Conakry|9.64|-13.58
GP|Pointe-à-Pitre|16.24|-61.53
GQ|Malabo|3.75|8.78
GR|Athens|37.98|23.73
GS|Grytviken|-54.28|-36.51
GT|Guatemala City|14.63|-90.51
GU|Hagåtña|13.48|144.75
GW|Bissau|11.86|-15.60
GY|Georgetown|6.80|-58.16
HK|Hong Kong|22.32|114.17
HM|Heard Island|-53.10|73.52
HN|Tegucigalpa|14.07|-87.19
HR|Zagreb|45.81|15.98
HT|Port-au-Prince|18.59|-72.31
HU|Budapest|47.50|19.04
ID|Jakarta|-6.21|106.85
IE|Dublin|53.35|-6.26
IL|Tel Aviv|32.09|34.78
IM|Douglas|54.15|-4.48
IN|Mumbai|19.08|72.88
IO|Diego Garcia|-7.31|72.41
IQ|Baghdad|33.31|44.36
IR|Tehran|35.69|51.39
IS|Reykjavík|64.15|-21.94
IT|Milan|45.46|9.19
JE|St. Helier|49.19|-2.11
JM|Kingston|18.02|-76.80
JO|Amman|31.95|35.93
JP|Tokyo|35.68|139.69
KE|Nairobi|-1.29|36.82
KG|Bishkek|42.87|74.59
KH|Phnom Penh|11.56|104.93
KI|South Tarawa|1.33|172.98
KM|Moroni|-11.70|43.26
KN|Basseterre|17.30|-62.72
KP|Pyongyang|39.04|125.76
KR|Seoul|37.57|126.98
KW|Kuwait City|29.38|47.99
KY|George Town|19.29|-81.38
KZ|Almaty|43.24|76.89
LA|Vientiane|17.98|102.63
LB|Beirut|33.89|35.50
LC|Castries|14.01|-60.99
LI|Vaduz|47.14|9.52
LK|Colombo|6.93|79.86
LR|Monrovia|6.30|-10.80
LS|Maseru|-29.31|27.48
LT|Vilnius|54.69|25.28
LU|Luxembourg|49.61|6.13
LV|Riga|56.95|24.11
LY|Tripoli|32.89|13.19
MA|Casablanca|33.57|-7.59
MC|Monaco|43.74|7.42
MD|Chișinău|47.01|28.86
ME|Podgorica|42.43|19.26
MF|Marigot|18.07|-63.08
MG|Antananarivo|-18.88|47.51
MH|Majuro|7.09|171.38
MK|Skopje|42.00|21.43
ML|Bamako|12.64|-8.00
MM|Yangon|16.87|96.20
MN|Ulaanbaatar|47.89|106.91
MO|Macau|22.20|113.54
MP|Saipan|15.18|145.75
MQ|Fort-de-France|14.62|-61.06
MR|Nouakchott|18.08|-15.98
MS|Brades|16.79|-62.21
MT|Valletta|35.90|14.51
MU|Port Louis|-20.16|57.50
MV|Malé|4.18|73.51
MW|Lilongwe|-13.96|33.79
MX|Mexico City|19.43|-99.13
MY|Kuala Lumpur|3.14|101.69
MZ|Maputo|-25.97|32.57
NA|Windhoek|-22.56|17.08
NC|Nouméa|-22.28|166.46
NE|Niamey|13.51|2.11
NF|Kingston|-29.05|167.96
NG|Lagos|6.52|3.38
NI|Managua|12.11|-86.24
NL|Amsterdam|52.37|4.90
NO|Oslo|59.91|10.75
NP|Kathmandu|27.72|85.32
NR|Yaren|-0.55|166.92
NU|Alofi|-19.06|-169.92
NZ|Auckland|-36.85|174.76
OM|Muscat|23.59|58.41
PA|Panama City|8.98|-79.52
PE|Lima|-12.05|-77.04
PF|Papeete|-17.54|-149.57
PG|Port Moresby|-9.44|147.18
PH|Manila|14.60|120.98
PK|Karachi|24.86|67.01
PL|Warsaw|52.23|21.01
PM|Saint-Pierre|46.78|-56.18
PN|Adamstown|-25.07|-130.10
PR|San Juan|18.47|-66.11
PS|Ramallah|31.90|35.20
PT|Lisbon|38.72|-9.14
PW|Ngerulmud|7.50|134.62
PY|Asunción|-25.26|-57.58
QA|Doha|25.29|51.53
RE|Saint-Denis|-20.88|55.45
RO|Bucharest|44.43|26.10
RS|Belgrade|44.79|20.45
RU|Moscow|55.76|37.62
RW|Kigali|-1.94|30.06
SA|Riyadh|24.71|46.68
SB|Honiara|-9.43|159.95
SC|Victoria|-4.62|55.45
SD|Khartoum|15.50|32.56
SE|Stockholm|59.33|18.07
SG|Singapore|1.35|103.82
SH|Jamestown|-15.92|-5.72
SI|Ljubljana|46.06|14.51
SJ|Longyearbyen|78.22|15.65
SK|Bratislava|48.15|17.11
SL|Freetown|8.48|-13.23
SM|San Marino|43.94|12.45
SN|Dakar|14.72|-17.47
SO|Mogadishu|2.05|45.32
SR|Paramaribo|5.85|-55.20
SS|Juba|4.86|31.57
ST|São Tomé|0.34|6.73
SV|San Salvador|13.69|-89.22
SX|Philipsburg|18.03|-63.05
SY|Damascus|33.51|36.28
SZ|Mbabane|-26.31|31.14
TC|Cockburn Town|21.46|-71.14
TD|N'Djamena|12.13|15.06
TF|Port-aux-Français|-49.35|70.22
TG|Lomé|6.13|1.22
TH|Bangkok|13.76|100.50
TJ|Dushanbe|38.56|68.79
TK|Fakaofo|-9.38|-171.25
TL|Dili|-8.56|125.56
TM|Ashgabat|37.96|58.33
TN|Tunis|36.81|10.18
TO|Nuku'alofa|-21.14|-175.20
TR|Istanbul|41.01|28.98
TT|Port of Spain|10.65|-61.51
TV|Funafuti|-8.52|179.20
TW|Taipei|25.03|121.57
TZ|Dar es Salaam|-6.79|39.21
UA|Kyiv|50.45|30.52
UG|Kampala|0.35|32.58
UM|Wake Island|19.28|166.65
UY|Montevideo|-34.90|-56.16
UZ|Tashkent|41.30|69.24
VA|Vatican City|41.90|12.45
VC|Kingstown|13.16|-61.22
VE|Caracas|10.48|-66.90
VG|Road Town|18.43|-64.62
VI|Charlotte Amalie|18.34|-64.93
VN|Ho Chi Minh City|10.82|106.63
VU|Port Vila|-17.73|168.32
WF|Mata-Utu|-13.28|-176.17
WS|Apia|-13.83|-171.76
XK|Pristina|42.66|21.17
YE|Sanaa|15.37|44.19
YT|Mamoudzou|-12.78|45.23
ZA|Johannesburg|-26.20|28.05
ZM|Lusaka|-15.39|28.32
ZW|Harare|-17.83|31.05
""")
# why: the countries whose listings name a state or province, each that country's table by name
PROVINCES: Final = {
    "US": _table("""
Alabama|Birmingham|33.52|-86.80
Alaska|Anchorage|61.22|-149.90
Arizona|Phoenix|33.45|-112.07
Arkansas|Little Rock|34.75|-92.29
California|Los Angeles|34.05|-118.24
Colorado|Denver|39.74|-104.99
Connecticut|Hartford|41.76|-72.68
Delaware|Wilmington|39.74|-75.55
District of Columbia|Washington|38.91|-77.04
Florida|Miami|25.76|-80.19
Georgia|Atlanta|33.75|-84.39
Hawaii|Honolulu|21.31|-157.86
Idaho|Boise|43.62|-116.20
Illinois|Chicago|41.88|-87.63
Indiana|Indianapolis|39.77|-86.16
Iowa|Des Moines|41.59|-93.62
Kansas|Kansas City|39.11|-94.63
Kentucky|Louisville|38.25|-85.76
Louisiana|New Orleans|29.95|-90.07
Maine|Portland|43.66|-70.26
Maryland|Baltimore|39.29|-76.61
Massachusetts|Boston|42.36|-71.06
Michigan|Detroit|42.33|-83.05
Minnesota|Minneapolis|44.98|-93.27
Mississippi|Jackson|32.30|-90.18
Missouri|Kansas City|39.10|-94.58
Montana|Billings|45.78|-108.50
Nebraska|Omaha|41.26|-95.93
Nevada|Las Vegas|36.17|-115.14
New Hampshire|Manchester|42.99|-71.46
New Jersey|Newark|40.74|-74.17
New Mexico|Albuquerque|35.08|-106.65
New York|New York|40.71|-74.01
North Carolina|Charlotte|35.23|-80.84
North Dakota|Fargo|46.88|-96.79
Ohio|Columbus|39.96|-83.00
Oklahoma|Oklahoma City|35.47|-97.52
Oregon|Portland|45.52|-122.68
Pennsylvania|Philadelphia|39.95|-75.17
Rhode Island|Providence|41.82|-71.41
South Carolina|Columbia|34.00|-81.03
South Dakota|Sioux Falls|43.54|-96.73
Tennessee|Nashville|36.16|-86.78
Texas|Dallas|32.78|-96.80
Utah|Salt Lake City|40.76|-111.89
Vermont|Burlington|44.48|-73.21
Virginia|Ashburn|39.04|-77.49
Washington|Seattle|47.61|-122.33
West Virginia|Charleston|38.35|-81.63
Wisconsin|Milwaukee|43.04|-87.91
Wyoming|Cheyenne|41.14|-104.82
"""),
    "CA": _table("""
Alberta|Calgary|51.05|-114.07
British Columbia|Vancouver|49.28|-123.12
Manitoba|Winnipeg|49.90|-97.14
New Brunswick|Moncton|46.09|-64.77
Newfoundland and Labrador|St. John's|47.56|-52.71
Northwest Territories|Yellowknife|62.45|-114.37
Nova Scotia|Halifax|44.65|-63.58
Nunavut|Iqaluit|63.75|-68.52
Ontario|Toronto|43.65|-79.38
Prince Edward Island|Charlottetown|46.24|-63.13
Quebec|Montreal|45.50|-73.57
Saskatchewan|Regina|50.45|-104.61
Yukon|Whitehorse|60.72|-135.06
"""),
}


def place_of(geolocation: str) -> Place | None:
    """The place a vast listing's geolocation names, by its state or province in the countries that name one and by
    its country's code elsewhere; None when it names no state or province, or a code or name no table holds."""
    name, _, code = geolocation.rpartition(",")
    name, code = name.strip(), code.strip().upper()
    found = PROVINCES[code].get(normal(name)) if code in PROVINCES else COUNTRIES.get(normal(code))
    if found is None:
        return None
    city, latitude, longitude = found
    return Place(name=name or code, city=city, latitude=latitude, longitude=longitude)


def km(a: Place, b: Place) -> float:
    """The great-circle distance between two places' cities in km, by the haversine formula."""
    lat_a, lon_a, lat_b, lon_b = map(math.radians, (a.latitude, a.longitude, b.latitude, b.longitude))
    h = math.sin((lat_b - lat_a) / 2) ** 2 + math.cos(lat_a) * math.cos(lat_b) * math.sin((lon_b - lon_a) / 2) ** 2
    return 2 * EARTH_KM * math.asin(math.sqrt(h))
