# Event data model

## Event names
An event name can be up to 64 characters long. Names are case sensitive, so Signup and signup are two different events. Lumen recommends the object-action style, for example Report Exported.

## Properties
Each event can carry up to 255 properties. A single property value can be at most 8 KB. Property names that start with a dollar sign are reserved for properties Lumen sets automatically, such as $browser and $country.

## Timestamps
Timestamps must be ISO 8601 strings in UTC. If no timestamp is sent, Lumen uses the time the event was received. Events with a timestamp more than 7 days in the past are rejected with error LMN-422, and so are events more than one hour in the future.

## Deduplication
If you send an event_id, Lumen drops any other event with the same event_id received within 24 hours. This makes retries safe. Without an event_id, retried events can be counted twice.

## User profiles
User properties set with identify are stored on the person profile and overwrite earlier values. A profile can hold up to 1,000 properties. Deleting a profile also deletes all events linked to it.
