---
title: Data warehouse schema
owner: Data
location: github.com/acme/data/dbt
---

# Data warehouse schema
Subscriptions, invoices and seats sync nightly from Stripe into the warehouse. The mrr model joins subscriptions to plan prices from the billing config.
