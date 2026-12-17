---
title: AML and KYC Basics for Indian Banks
source: Study notes (authored for this project)
date: 2026-12-16
category: aml_regulation
---

# AML and KYC Basics for Indian Banks

## The three stages of money laundering

1. **Placement**: introducing illicit cash or funds into the financial system (for example cash deposits split below reporting thresholds, called *structuring* or *smurfing*).
2. **Layering**: moving the money through many transactions and accounts to hide its origin (rapid transfers across mule accounts, shell companies, cross-border wires).
3. **Integration**: bringing the "cleaned" money back into the legitimate economy (property, luxury goods, business investments).

## Legal and regulatory framework

- **Prevention of Money Laundering Act, 2002 (PMLA)** and the **PML (Maintenance of Records) Rules, 2005** form the legal base for AML in India.
- **Financial Intelligence Unit - India (FIU-IND)** receives, analyses and disseminates reports from reporting entities such as banks.
- The **RBI Master Direction - Know Your Customer (KYC) Direction, 2016** (amended periodically) sets out customer due diligence requirements for regulated entities.

## Key reports filed with FIU-IND

| Report | What triggers it |
|---|---|
| **Cash Transaction Report (CTR)** | Cash transactions above ₹10 lakh, or a series of integrally connected cash transactions that together exceed ₹10 lakh within a month |
| **Suspicious Transaction Report (STR)** | Any transaction (of any amount, including attempted transactions) that gives rise to reasonable suspicion; filed within 7 working days of concluding that it is suspicious |
| **Counterfeit Currency Report (CCR)** | Counterfeit notes detected |
| **Non-Profit Organisation Transaction Report (NTR)** | Receipts by non-profit organisations above the prescribed threshold |

Records of transactions and identity documents must generally be preserved for **five years**. Customers must not be told that an STR has been filed; this is called the **tipping-off** prohibition.

## Customer Due Diligence (CDD)

- **Identification and verification** using officially valid documents, Aadhaar-based e-KYC (where permitted), or Video-based Customer Identification Process (V-CIP).
- **Beneficial ownership**: for companies and trusts, identify the natural persons who ultimately own or control the customer.
- **Risk categorisation**: customers are classified as low, medium or high risk based on identity, occupation, geography, products used and transaction patterns.
- **Enhanced Due Diligence (EDD)** applies to higher-risk customers, including Politically Exposed Persons (PEPs) and non-face-to-face relationships with elevated risk.

## Periodic KYC updation

Under the RBI KYC Direction, KYC must be refreshed periodically according to risk: at least once every **two years for high-risk**, every **eight years for medium-risk** and every **ten years for low-risk** customers. Re-KYC is also a useful moment to spot accounts whose activity no longer matches their profile, such as dormant accounts turned into mule accounts.

## Transaction monitoring and AML

Banks must monitor transactions on an ongoing basis against the customer's profile. Alerts from rules or machine-learning models are reviewed by analysts, who decide whether to close the alert, escalate it, or file an STR. Good AML programmes track alert volumes, false-positive rate, investigation turnaround time and STR conversion rate.
