# Retentra reference register

GCI World 2026 final assignment · Company A · Piyush Madheshiya  
All public sources verified on 23 November 2026. IDs below can be used in the Omnicampus References field.

## Market evidence

- **R1 · AT&T.** *AT&T Delivers Strong Second-Quarter Results as Investment-Led Strategy Gains Momentum*, 22 July 2026. AT&T reported 0.86% postpaid **phone** churn in Q2 2026. Slide 3 uses the published phone measure as US market context. [Issuer release](https://about.att.com/story/2026/2q-earnings.html)
- **R2 · T-Mobile US.** *T-Mobile Delivers Continued Strong Account Growth, Translating into Industry-Leading Service Revenue Growth Driven by Widening Differentiation*, 23 July 2026. T-Mobile reported 0.99% postpaid **account** churn in Q2 2026. An account may cover multiple lines. Slide 3 preserves the issuer’s denominator. Company A’s operational churn rate requires its own measurement. [Issuer release](https://investor.t-mobile.com/news-releases/news-release-details/t-mobile-delivers-continued-strong-account-growth-translating)

## Research and methods

- **R3 · Aurélie Lemmens and Christophe Croux.** *Bagging and Boosting Classification Trees to Predict Churn*, Journal of Marketing Research 43(2), May 2006. The historical wireless churn tournament used a balanced estimation sample and a future 31–60-day churn window. Its approximately 1.8% monthly rate motivates the base prevalence scenario. The paper provides a research precedent. Direct provenance of the assignment records and present-day Company A prevalence require separate evidence. Slides 3–4 and notebook §§2–4. [Author manuscript](https://pure.uvt.nl/ws/files/1425373/lemmens_bagging.pdf)
- **R4 · Eva Ascarza.** *Retention Futility: Targeting High-Risk Customers Might Be Ineffective*, Journal of Marketing Research 55(1), 1 February 2018. Two field experiments illustrate how customer response to outreach can differ from baseline churn propensity. This motivates the randomized control in slide 14 and notebook §14. Retentra’s assumed 30% incremental save rate is a scenario input. [Publisher](https://journals.sagepub.com/doi/10.1509/jmr.16.0163)
- **R5 · Marco Saerens, Patrice Latinne and Christine Decaestecker.** *Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure*, Neural Computation 14(1), 2002. Under a shift in class priors with stable class-conditional distributions, probabilities can be adjusted to the new prior. Retentra sets prevalence by scenario and checks calibration separately. Slides 4 and 13 and notebook §§4, 10, 13. [Authors’ institutional record](https://research.dial.uclouvain.be/entities/publication/ff0a9d02-c8d6-4e6a-8320-5665e5cb85ba)
- **R6 · Thomas Verbraken, Wouter Verbeke and Bart Baesens.** *A Novel Profit Maximizing Metric for Measuring Classification Performance of Customer Churn Prediction Models*, IEEE Transactions on Knowledge and Data Engineering 25(5), 2013, pp. 961–973. The authors evaluate churn models by incorporating campaign economics. This motivates evaluating targeting on contribution as well as discrimination. The project uses its own frozen financial formula and assumptions. Slides 11–13 and notebook §12. [Authors’ institutional record](https://researchportal.vub.be/en/publications/a-novel-profit-maximizing-metric-for-measuring-classification-per/)
- **R7 · Tianqi Chen and Carlos Guestrin.** *XGBoost: A Scalable Tree Boosting System*, 2016, revised 10 June. Describes the tree-boosting algorithm used in the project’s model comparison. Slides 8–9 and notebook §9. [Authors’ paper](https://arxiv.org/abs/1603.02754)
- **R8 · Scott M. Lundberg and Su-In Lee.** *A Unified Approach to Interpreting Model Predictions*, Advances in Neural Information Processing Systems 30, 2017. SHAP attributes a model prediction to its inputs. Slide 10 and notebook §11 use this interpretation alongside grouped permutation results. Intervention effects require experimental evidence. [Conference proceedings](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)

## Company A and submission materials

| Evidence | Issuer or author and record | Use |
|---|---|---|
| Company A assignment data | Course-provided `Client.csv`, `Record.csv` and `ENG_Company _A_ Dataset Overview.docx`, supplied with the 2026 assignment | Merge keys, measurement descriptions and future outcome definition. The trailing revenue window is documented. Operational timestamp and billing-posting latency remain unresolved. |
| Retentra development evidence | Project owner’s decision register, M1 integrity record, M2 tables 17–19 and 29, M3 feature registry and fold comparisons, M4 interpretation and policy records | Slides 4–11. The notebook describes development selection and labels the subsequent challenger study as exploratory. |
| Retentra frozen evaluation | M5 `test_report.json` and tables 48–53, policy, model metadata, pilot power calculation and single-use manifest | Slides 2 and 9–14. The release verifies saved aggregate evidence. It projects conditional campaign outcomes under stated assumptions. |
| Assignment requirements | University of Tokyo Matsuo/Iwasawa Lab, GCI World 2026 final assignment `README.docx` and `final_assignment_tutorial.pdf`, accessed 23 November 2026 | Official portal, file formats, filename, size, deck length and references requirements. |
| Presentation design | Piyush Madheshiya, `Retention_Radar_GCI2026.pptx`, November 2026, author-supplied | Visual starting point and author identification. Numerical claims in the released slides use the frozen evidence. |

## Generative AI disclosure

OpenAI Codex assisted with project code, verification, research, editorial work and presentation production. The course requires a shareable conversation-history URL in the Omnicampus References field. No shareable URL was supplied or located in the project records at release. The project owner must add the actual link or links before submission.
