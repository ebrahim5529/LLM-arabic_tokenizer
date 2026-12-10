import re

DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"
ALEF_VARIANTS = re.compile(r"[إأآٱ]")
ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_arabic(
    text: str,
    remove_diacritics: bool = True,
    normalize_alef: bool = True,
    normalize_yaa: bool = True,
    normalize_taa_marbuta: bool = False,
    western_digits: bool = True,
) -> str:
    if remove_diacritics:
        text = DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    if normalize_alef:
        text = ALEF_VARIANTS.sub("ا", text)
    if normalize_yaa:
        text = text.replace("ى", "ي")
    if normalize_taa_marbuta:
        text = text.replace("ة", "ه")
    if western_digits:
        text = text.translate(ARABIC_INDIC_DIGITS)
    return re.sub(r"\s+", " ", text).strip()
