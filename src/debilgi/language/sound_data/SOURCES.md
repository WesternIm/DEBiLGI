# Sources and scope of the sound floor

These files describe an **orthographic approximation** of the articulatory
feature space. They are not a pronunciation dictionary, a grammar, a list of
suffixes, or a learned model. They are developer-supplied sensory priors.
The spelling itself must remain intact, including casing, diacritics and
characters without an assigned sound.

## Numerical features (PanPhon)

* Mortensen, D. R., Littell, P., Bharadwaj, A., Goyal, K., Dyer, C., Levin, L.
  (2016), [PanPhon: A Resource for Mapping IPA Segments to Articulatory Feature
  Vectors](https://aclanthology.org/C16-1328/), COLING, pp. 3475–3484.
* Data: [PanPhon 0.19.1, ipa_all.csv](https://github.com/dmort27/panphon/blob/f66df90e179179696e21991993bf06b8e9cebfba/panphon/data/ipa_all.csv),
  commit `f66df90e179179696e21991993bf06b8e9cebfba`.
  Original CSV SHA-256:
  `5d0163496db1265e7082ce6071a30b2874509e01c0ccd9071444b5425f048643`.
  License: MIT (Copyright 2015 Carnegie Mellon University), the original
  [license](https://github.com/dmort27/panphon/blob/f66df90e179179696e21991993bf06b8e9cebfba/LICENSE.txt)
  is copied verbatim as `PanPhon-LICENSE.txt`.
* Transformation: select 66 existing IPA rows (all required for the four
  letter maps, plus common IPA segments for new experimental alphabets);
  store the header order unchanged; normalize the IPA key to NFC; convert
  the source characters `-`, `0`, `+` to integers -1, 0, +1. No feature value
  has been inferred, smoothed, recolored, or optimized for morphology.
  The 24 dimensions are those of this *release* (the 2016 paper describes
  the earlier 21-dimensional resource).

Axes: syl (syllabic), son (sonorant), cons (consonantal), cont
(continuant), delrel (delayed release), lat (lateral), nas (nasal),
strid (strident), voi (voice), sg (spread glottis), cg (constricted glottis),
ant (anterior), cor (coronal), distr (distributed), lab (labial),
hi (high), lo (low), back (back), round (rounding), velaric, tense, long,
hitone, hireg.

These dimensions describe different properties; they are not acoustic
frequencies, and not statistically independent variables. The feature values
are categorical and may leave properties unspecified (0). A distance in this
space is a model of similarity, not a physical measurement. Some distinct
IPA segments have identical vectors in PanPhon, making exact spelling and
uncertainty essential.

## Orthographic approximations

Mappings were created for this experiment, not copied from a G2P dictionary.
They use one representative IPA segment per single lowercase Unicode letter.
No contextual phonology or script conversion rules are installed.

| File | Mapped letters | Primary linguistic reference / caveat |
| --- | ---: | --- |
| ru.json | 31 | Yanushevskaya & Bunčić (2015), [Russian](https://www.cambridge.org/core/journals/journal-of-the-international-phonetic-association/article/russian/55589EC639ADEF1764B5ECD0B76970FA). Soft/hard signs remain L0-only; no unstressed vowel reduction, devoicing, context-sensitive palatalization, or iotation in я/ё/ю/е. |
| kk.json | 40 | McCollum & Chen (2021), [Kazakh](https://doi.org/10.1017/S0025100319000185); compare [Idiosyncratically Transparent Vowels in Kazakh, orthographic conventions](https://bpb-us-e2.wpmucdn.com/websites.umass.edu/dist/b/18881/files/2013/08/bowman.pdf). The broad one-segment choices [ɑ], [e], [ɯ], [ɪ], [ʊ], [y], etc. omit diphthongs, context and dialect; и and у are represented very approximately. Cyrillic only. |
| tr.json | 28 | Zimmer & Orgun (1992), [Turkish](https://doi.org/10.1017/S0025100300004588). The letter ğ has no single generally reliable corresponding segment; leave it L0-only. Both ı and i are distinct mappings. Capital I/İ require care; no special casing rules are supplied by these lowercase tables. No vowel harmony is encoded. |
| en.json | 25 | [American English: Southern Michigan](https://doi.org/10.1017/S0025100303001221) (2003); [Cambridge English IPA pronunciation key](https://dictionary.cambridge.org/pronunciation/english/ipa). English one-letter mapping is particularly weak: c and g have context-dependent pronunciations, vowels have multiple pronunciations, digraphs and silent letters are not treated. x, often multi-segment, remains L0-only. |

The tables deliberately permit collisions such as Russian а/я, English c/k/q,
etc. They do not claim such strings mean the same thing. In particular, in
unmodified PanPhon [d] and [t] differ in voice; [b] and [p] likewise; Turkish
[o] and [ø], [u] and [y], and Kazakh [ɯ] and [ɪ] differ in backness only.
But [ɑ] and [e] differ in three coordinates (delrel, lo, back); [ʁ] and [ɡ]
differ in cont and hi. Thus "one shift" may be a compound transformation,
not literally one PanPhon coordinate. We did not change the table to force
this result.

## PHOIBLE (cross-check only; no imported rows)

Moran, S. & McCloy, D. (eds.) (2019),
[PHOIBLE 2.0](https://phoible.org/about), published online with CC BY-SA 3.0
license; [development repository](https://github.com/phoible/dev) currently
specifies CC BY 4.0 for data. The pinned 2019 Git tag
[dev/v2.0](https://github.com/phoible/dev/tree/862bec9af5db42e3c9ceedeaa378bf4c6fa0ec8b)
instead contains an MIT license in its data folder and GPL-3.0 for the
root software. The CLDF v2.0 archive
([DOI 10.5281/zenodo.2593234](https://doi.org/10.5281/zenodo.2593234);
[Git tag 350563f](https://github.com/cldf-datasets/phoible/tree/350563f179293254be2f92886d6fa8ba8e7cbbb2))
was checked from Git after the Zenodo download was refused by its server. The
Zenodo release metadata for the pinned CLDF record lists CC BY 3.0 Unported;
no PHOIBLE rows are incorporated, so these differing notices do not license
this PanPhon-derived table.
The differing license notices are one reason to avoid mixing data sources.

Our check compared the selected unique IPA strings against the union of
inventories for the corresponding ISO 639-3 code, after NFC only:

| ISO | Number of PHOIBLE inventories | Matching selected IPA strings |
| --- | ---: | ---: |
| rus | 3 | 25/27 |
| kaz | 0 | unavailable |
| tur | 4 | 23/28 |
| eng | 9 | 22/23 |

These numbers are merely exact-symbol overlap, not pronunciation accuracy.
E.g., affricate notation can differ. There was no Kazakh inventory in either
checked 2019 Git table under ISO kaz; the Kazakh mapping is based on the
linguistic descriptions above instead. Neither PHOIBLE values or inventories,
nor its tool/code, are distributed in this repository. The computational
space is entirely the selected, attributed PanPhon feature values.
