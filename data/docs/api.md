# API reference

## Authentication
The REST API uses bearer tokens. Create a token in Settings > API keys. Tokens are scoped to a single workspace and can be read-only or read-write.

## Rate limits
The API allows 100 requests per minute on Starter, 1,000 requests per minute on Growth and 5,000 requests per minute on Enterprise. When you exceed the limit the API returns HTTP 429 with a Retry-After header in seconds.

## Error codes
Error LMN-401 means the token is missing or invalid. Error LMN-403 means the token does not have permission for the workspace. Error LMN-422 means the event payload failed schema validation; the response body lists the invalid fields.

## Webhooks
Webhooks deliver events to your endpoint with an HMAC-SHA256 signature in the X-Lumen-Signature header. Failed deliveries are retried with exponential backoff for up to 24 hours.
