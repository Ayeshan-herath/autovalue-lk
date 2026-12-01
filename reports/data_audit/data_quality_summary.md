# Data quality audit

Measured on available training files only. Counts are descriptive, not cleaning decisions.

- **historical**: 9,788 rows, 17 columns; 0 exact duplicate rows; 0 null prices; 9788 parsable plain amounts, 0 non-positive amounts. Parsing does not establish valid currency or unit.
- **feb_2026**: 3,525 rows, 15 columns; 438 exact duplicate rows; 0 null prices; 3525 parsable plain amounts, 0 non-positive amounts. Parsing does not establish valid currency or unit.
  Advertisement URL duplicate rows beyond first: 438.
- **may_2026**: 10,931 rows, 11 columns; 0 exact duplicate rows; 0 null prices; 9009 parsable plain amounts, 0 non-positive amounts. Parsing does not establish valid currency or unit.

Historical and February have 810 shared unique make/model/year keys, weak cross-source candidates rather than confirmed duplicate vehicles. May has 1922 amounts not parsed by the conservative parser; 1922 mention negotiable. February contains unusual transmission and fuel categories requiring review. May has 3 rows missing title or year; title does not establish a separately validated make and model.

Historical price values appear on a different scale from the February amounts; source units are unverified. May fields contain combined text and require semantic investigation. Exact duplicate counts include all columns, including identifiers. Cross-source matches are candidates only. Collection dates are inferred from filenames except where supported by file metadata; all reuse permissions remain unverified. See notebook for detailed results. November labels and distributions were not inspected.
