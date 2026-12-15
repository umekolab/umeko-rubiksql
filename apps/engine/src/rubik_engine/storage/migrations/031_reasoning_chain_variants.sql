-- The two presentations share one recorded-fact snapshot and independent caches.
ALTER TABLE reasoning_chains ADD COLUMN model_led_json TEXT;
