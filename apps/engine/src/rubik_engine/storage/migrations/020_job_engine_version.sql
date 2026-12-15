-- Historical jobs deliberately remain NULL; their engine version was not recorded.
ALTER TABLE jobs ADD COLUMN engine_version TEXT;
