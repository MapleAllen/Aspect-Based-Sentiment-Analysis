"""XML parsing, cleaning, splitting, and Hugging Face dataset utilities."""

from absa_electra.data.cleaning import (
    clean_atsa_xml,
    correct_aspect_offsets,
    drop_sentences_without_aspect_terms,
    split_xml_file,
)
from absa_electra.data.parsers import (
    parse_acsa_xml,
    parse_atsa_xml,
    parse_xml_samples,
    sanitize_xml_file,
    write_acsa_xml,
    write_atsa_xml,
)

__all__ = [
    "clean_atsa_xml",
    "correct_aspect_offsets",
    "drop_sentences_without_aspect_terms",
    "parse_acsa_xml",
    "parse_atsa_xml",
    "parse_xml_samples",
    "sanitize_xml_file",
    "split_xml_file",
    "write_acsa_xml",
    "write_atsa_xml",
]
