# Ethics determination package (to submit to the institutional review board)

**Nothing here is an approval.** The study team must submit these materials and wait for
the board's written determination before clinicians rate any output. Record the board's
name, reference number and date in the manuscript only after receiving them.

## What the study involves

| Element | Description |
|---|---|
| Patients | None. No patient is contacted, treated or observed. |
| Patient data | None. Inputs are public examination questions (MedQA-US) and synthetic vignettes with invented details. A screening script rejects vignettes containing dates, record numbers, phone numbers or e-mail addresses. |
| Clinicians | Licensed clinicians act as study personnel: they write and adjudicate vignettes, rate system outputs and, in one arm, review escalated outputs while their review time is logged. |
| Risk | No output reaches clinical care. Main risk is rater time and burden. |
| Data collected about clinicians | Rater ID codes, ratings and review time. No personal or health information. |

## Likely determination

Many institutions classify this design as **not human-subjects research**, because the
clinicians are investigators or study staff rather than research subjects and no
identifiable private information is collected. Some boards instead treat the
oversight-time measurement as research on the clinicians and grant an **exempt**
determination, typically under the category for research involving minimal-risk
procedures with adult participants. The board decides; do not assume either outcome.

## Documents to submit

1. Protocol (docs/PROTOCOL.md) and statistical analysis plan.
2. Vignette authoring procedure and schema (docs/DATASET.md, data/vignette_schema.json).
3. Rating guide and rubric (annotation/README.md, docs/EVALUATION_RUBRIC.md) and the blank forms (annotation/forms/).
4. Statement that no patient data are used, with the identifier-screening procedure.
5. Data-management plan: where ratings are stored, who holds the blinding key, retention period.
6. If clinicians are not co-investigators: an information sheet that explains the task, the time involved, voluntary participation and how ratings are stored.

## Draft request (adapt to the board's form)

> We request a determination for an offline evaluation of an experimental clinical
> decision-support research prototype. The study uses public examination questions and
> synthetic clinical vignettes; it involves no patients and no patient data. Clinicians
> participate as study personnel who write vignettes, rate system outputs and review
> escalated outputs, with review time recorded under anonymous rater codes. No output is
> used in patient care. We believe the study is not human-subjects research [or: eligible
> for exemption]. Protocol, rating materials and data-management plan are attached.

## Manuscript wording once a determination exists

> The study protocol was reviewed by the XXX Institutional Review Board (reference XXX),
> which determined that [it does not constitute human subjects research / it is exempt].
> Study procedures comply with the World Medical Association Declaration of Helsinki.
