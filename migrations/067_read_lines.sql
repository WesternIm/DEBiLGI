-- What a message says once its words are told apart: read when it comes, and not anew each time the
-- talk is looked back at. The message itself stays as it was written (events).
CREATE TABLE language_read_lines (
    event_id TEXT PRIMARY KEY REFERENCES events(event_id) ON DELETE CASCADE,
    heard_with TEXT NOT NULL,
    text TEXT NOT NULL
);
