**Agreement of LIME With SHAP**

| Set-up | Top-5 overlap | Top-10 overlap | Seed stability | Spearman | Sign agreement | Locality gap |
|---|---|---|---|---|---|---|
| No discretization, raw weights | 36% | 35% | 0.67 | 0.02 | 52% | 0.00 |
| No discretization, contributions | 56% | 52% | 0.75 | 0.67 | 90% | 0.54 |
| Library default | 23% | 11% | 0.32 | 0.73 | 92% | 0.66 |
| Local LIME (proposed) | 48% | 55% | 0.83 | 0.64 | 73% | 0.51 |

150 test applicants (50 per band), first of 5 seeds. Seed stability: overlap (Jaccard) of the top five features between seeds. Spearman on SHAP's top 25 features; sign agreement on its top five. Locality gap: rank correlation with the applicant's own SHAP values minus that with another applicant's.
