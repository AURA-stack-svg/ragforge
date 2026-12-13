# Uptime, incidents and maintenance

## Status page
Current system status and past incidents are published at status.lumen.example. Anyone can subscribe to updates by email.

## Service credits
The Enterprise uptime SLA is measured per calendar month. If monthly uptime falls below 99.95%, the customer receives a credit of 10% of that month's fee. Below 99.0%, the credit is 25%. Credits must be requested within 30 days of the end of the affected month. Starter and Growth plans do not include service credits.

## Incident response
Severity 1 incidents, where data collection or the app is down for all customers, get a first public update within 30 minutes. Severity 2 incidents get a first update within 2 hours. A written post-incident review is published within 5 business days of every Severity 1 incident.

## Data collection during outages
The ingestion API is separate from the web app. If the app is down, events are still accepted and processed once the app recovers, so no data is lost.

## Planned maintenance
Planned maintenance happens on Sundays between 02:00 and 04:00 UTC. Customers are notified at least 72 hours in advance on the status page.
