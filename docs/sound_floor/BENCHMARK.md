# Independent evaluation protocol

The evaluator contains hand-authored prompts and synthetic rules; the learner
receives only raw strings. Train/dev/final generator seeds are disjoint. Each
mini-paradigm hides one allomorph completely from its own lesson, and final
roots are withheld. Evaluate exact reconstruction and target in candidate set
separately. Examples are limited and may include artificial words, especially
Kazakh forms; this is a controlled mechanism test rather than a normative
native-language exam. No human grammatical labels are supplied to the learner.

Natural text: external, pinned UD release r2.15, Russian PUD, Kazakh KTB, Turkish
IMST, English PUD. Each test file is locally randomized by seed before splitting
65/15/20; the middle 15% is exclusively for evaluator label mapping, not
training. Cap first 180 training sentences, 60 dev, 90 final; discard remaining
rows. No surface form, lemma, POS, or role column is passed to model training;
only the original sentence text. Separate known surface, novel form/seen
external lemma, and novel lemma. Each stratum takes at most 240 tokens. Gold
lemmas measure strict exact agreement, and root-vs-lemma is a deliberately
limited proxy, not segmentation accuracy. UD UPOS is mapped from anonymous
predictions on dev only; this does not measure dependency roles unless they
are explicitly produced. External dictionary is scored against the same human
UD labels. File SHA256 is recorded. Corpora not distributed.

Data:
https://universaldependencies.org/treebanks/ru_pud/ (manually annotated)
https://universaldependencies.org/treebanks/kk_ktb/
https://universaldependencies.org/treebanks/tr_imst/ (converted manual annotation)
https://universaldependencies.org/treebanks/en_pud/ (automatically converted and manually corrected)

Minimal-pair contrasts explicitly supplied at evaluation are independent
semantic judgements, not an unsupervised discovery demonstration.
The toy typo dictionary is fixed and shared by controls; nearest ties abstain.
Slang probes are hand-labelled, not corpus UD gold. Distinguish cold/warm
queries, include formula discovery cost elsewhere; timings here include
interpreter and system scheduling noise. No final outcomes used for tuning.

The corpus sentence split uses fixed seed 8123, and corpus final evaluation
can only run with --split final. The final examples were not read before
freezing this protocol. OpenCorpora tags are mapped to UD for the external
reference by an explicit evaluator-side approximate POS/Case mapping;
Case compared on tokens possessing gold Case only. Proper nouns, conjunction
subtypes and participles are not mapped perfectly; see the strict gold lemma
score for the cleaner comparison. Case and POS are morphological proxy
categories, not full syntactic/semantic roles.

Pre-final protocol correction after dev only: discovery and verification
relations must have disjoint lexical root support, so each suffix paradigm
receives its own randomly partitioned root subset and independently observed
bare forms. The test still withholds a full target allomorph and new roots;
this is a controlled reading/writing micro-world with artificial context
frames. The earlier dev design reused all roots across every pair and made
independent confirmation mathematically impossible. No final examples were
opened for this correction.

The original common-root protocol remains the primary "shifts" series.
The supplementary "diagnostics" series uses disjoint root subsets, with
bare forms in independent frames. It also introduces invented_strong:
32 new letters, independent binary feature vectors, previously unseen
source+target sound pair (distinct letter pairs across suffix families).
Frozen before final; actual final outcomes never informed these rules.

Russian reference familiarity is also stratified independently by
pymorphy3.word_is_known; this is separate from learner train-set familiarity.
Both analyses use the same human UD lemma. Coverage of both held target
letters in the strong synthetic training raw text is explicitly measured.
