# Integrations

## Data warehouse destinations
Lumen can sync raw events to Snowflake, BigQuery, Amazon Redshift and Databricks. A destination is configured in Settings > Destinations with a service account that has write access to one schema. Starter workspaces can connect one destination, Growth workspaces up to five, and Enterprise workspaces an unlimited number.

## Sync frequency
Starter destinations sync once a day. Growth destinations sync every hour. Enterprise destinations sync every 15 minutes. A failed sync is retried automatically three times, and the workspace admins get an email if all retries fail.

## Segment
Lumen can be added as a destination in Segment, so teams that already collect data with Segment do not need to install the Lumen tracker. Events arrive with their original Segment message ID, which Lumen uses for deduplication.

## Slack
The Slack integration posts scheduled reports and alert notifications to a channel. It is installed from Settings > Integrations and needs a Slack workspace admin to approve it.

## Salesforce
The Salesforce integration copies account-level metrics, such as weekly active users per account, onto Salesforce account records once a day. It is only available on the Enterprise plan.
