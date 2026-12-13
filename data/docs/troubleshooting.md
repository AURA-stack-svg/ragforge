# Troubleshooting

## Events are not showing up
New events normally appear in charts within 5 minutes. If they do not, open Settings > Debugger, which shows the last 100 events the workspace received, including rejected ones and the reason they were rejected.

## Ad blockers
Some ad blockers block the tracker. On Growth and Enterprise, you can send events through your own subdomain by adding a CNAME record that points to Lumen, which most blockers do not block.

## Debug mode
Calling lumen.debug(true) in the browser console makes the JavaScript tracker log every event it sends and every response from the API.

## Payload too large
Error LMN-413 means a batch request was larger than 1 MB. Send smaller batches; the SDKs split batches automatically.

## Duplicate events
Error LMN-409 is returned when an event_id has already been received in the last 24 hours. It is safe to ignore during retries.

## Server errors
Error LMN-500 means an internal error on Lumen's side. The request can be retried safely, and the SDKs do this automatically.

## Wrong country or city
Country and city come from the IP address. Traffic sent through a VPN or a corporate proxy shows the location of the VPN or proxy.
