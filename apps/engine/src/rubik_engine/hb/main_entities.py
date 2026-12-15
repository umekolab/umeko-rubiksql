"""main d59cf55 Entity declarations, parameterized only by the configured vector dimension."""
import heavenbase as hb
from rubiksql_hb.embedding import embed, embed_title, embed_rule_desc


def define_entities(EMBEDDING_DIM):
    class DatabaseEntity(hb.Entity):
        """Database-level overview for one external database.

        One row per database. ``profile_desc`` is the model-facing summary that has no
        natural home at table or column grain: which of several same-named columns
        (url, points, name) belongs to which table, which table is cumulative versus
        per-event, and any cross-table reading conventions. It renders at the top of
        ``get_db_info`` — passively, on every schema read, with no retrieval step —
        because the model needs it at the moment it scans the schema to pick tables,
        before it knows what to retrieve.
        """
        db_id        = hb.field(hb.ShortText,  desc="Database name").required()
        profile_desc = hb.field(hb.LongText, desc="Attributed database overview; observed facts and documented or inferred semantics remain distinct").default("")
        knowledge_metadata = hb.field(hb.Json, desc="Source business documentation with provenance and merge conflicts").default({})

    class TableEntity(hb.Entity):
        """Schema metadata for one table in an external database."""
        db_id        = hb.field(hb.ShortText,           desc="Database name").required()
        name         = hb.field(hb.ShortText,           desc="Table name").required()
        desc         = hb.field(hb.MediumText,          desc="Official docs: what this table stores").default("")
        # LLM layer, mirroring ColumnEntity: `desc` holds official documentation, profile_desc
        # the generated analysis (grain, sibling-table contrasts, derived-column semantics).
        # db_info/tab_info compose the two at serving time.
        profile_desc = hb.field(hb.LongText, desc="Grounded table overview with documented grain and declared relationships").default("")
        knowledge_metadata = hb.field(hb.Json, desc="Table business documentation with provenance and merge conflicts").default({})
        n_rows   = hb.field(hb.Integer,             desc="Stored row count, possibly estimated; knowledge_metadata carries its source and estimate status").optional()
        pks      = hb.field(hb.Array[hb.ShortText], desc="Primary key column names").default([])
        disabled = hb.field(hb.Boolean,             desc="Exclude from schema").default(False)

    class ColumnEntity(hb.Entity):
        """Schema metadata for one column in an external database table."""
        db_id         = hb.field(hb.ShortText,  desc="Database name").required() \
                           .store(to="main", strategy="inline") \
                           .store(to="vec", strategy="inline")
        table_name    = hb.field(hb.ShortText,  desc="Parent table name").required() \
                           .store(to="main", strategy="inline") \
                           .store(to="vec", strategy="inline")
        name          = hb.field(hb.ShortText,  desc="Column name").required()
        datatype_orig = hb.field(hb.LongText, desc="Complete raw SQL type, including nested type definitions").optional()
        datatype_anno = hb.field(hb.ShortText,  desc="Semantic type: TEXT / CATEGORICAL / INTEGER / FLOAT / BOOLEAN").optional()
        desc          = hb.field(hb.MediumText, desc="What this column represents").default("")
        desc_vec      = hb.field(hb.Vector[EMBEDDING_DIM], desc="Embedding of desc for fuzzy column search") \
                           .required() \
                           .store(to="vec", strategy="vector") \
                           .compute(embed, inputs=["desc"])
        profile_desc  = hb.field(hb.LongText, desc="Attributed column observations and interpretations; not a sealed profile publication").default("")
        profile_metrics = hb.field(hb.Json, desc="Structured maintenance-window column observations; unsealed, with unsupported metrics and inference labels").default({})
        knowledge_metadata = hb.field(hb.Json, desc="Column documentation, expected-value/format claims, provenance and merge conflicts").default({})
        is_pk         = hb.field(hb.Boolean,    desc="Part of primary key").default(False)
        fk_ref        = hb.field(hb.ShortText,  desc="FK reference, e.g. users.id").optional()
        disabled      = hb.field(hb.Boolean,    desc="Exclude from schema").default(False)

    class ColumnProfileVectorEntity(hb.Entity):
        """One immutable, version-filtered external-source column-profile vector.

        The logical ``main`` store remains authoritative for exact facts and the active
        pointer. This entity is deliberately routed only to ``vec`` and carries just the
        compact text, vector, and reconciliation metadata required for filtered search.
        """

        source_id = hb.field(hb.ShortText, desc="Logical read-only source id").required() \
            .store(to="vec", strategy="inline")
        version_id = hb.field(hb.ShortText, desc="Immutable profile version").required() \
            .store(to="vec", strategy="inline")
        snapshot_id = hb.field(hb.ShortText, desc="Fixed source snapshot id").required() \
            .store(to="vec", strategy="inline")
        schema_name = hb.field(hb.ShortText, desc="Source schema").required() \
            .store(to="vec", strategy="inline")
        table_name = hb.field(hb.MediumText, desc="Schema-qualified source relation").required() \
            .store(to="vec", strategy="inline")
        column_name = hb.field(hb.ShortText, desc="Source column").required() \
            .store(to="vec", strategy="inline")
        data_type = hb.field(hb.MediumText, desc="Reflected source data type").required() \
            .store(to="vec", strategy="inline")
        profile_text = hb.field(hb.LongText, desc="Compact empirical profile text").required() \
            .store(to="vec", strategy="inline")
        fact_digest = hb.field(hb.MediumText, desc="Exact-fact digest for this column").required() \
            .store(to="vec", strategy="inline")
        artifact_digest = hb.field(hb.ShortText, desc="Complete logical-main stage digest").required() \
            .store(to="vec", strategy="inline")
        artifact_item_count = hb.field(hb.Integer, desc="Complete version vector count").required() \
            .store(to="vec", strategy="inline")
        embedding_model = hb.field(hb.ShortText, desc="Embedding model revision").required() \
            .store(to="vec", strategy="inline")
        vector_digest = hb.field(hb.ShortText, desc="SHA-256 of stored float32 vector").required() \
            .store(to="vec", strategy="inline")
        record_digest = hb.field(hb.ShortText, desc="SHA-256 of stored profile metadata").required() \
            .store(to="vec", strategy="inline")
        profile_vec = hb.field(
            hb.Vector[EMBEDDING_DIM],
            desc="Embedding of compact profile text",
        ).required() \
            .store(to="vec", strategy="vector") \
            .compute(embed, inputs=["profile_text"])

    class ExampleEntity(hb.Entity):
        """A historical NL→SQL example for few-shot retrieval."""
        db_id        = hb.field(hb.ShortText,  desc="Database this example belongs to").required() \
                          .store(to="main", strategy="inline") \
                          .store(to="vec", strategy="inline")
        name         = hb.field(hb.ShortText,  desc="Short label for this example, used as id seed").required()
        question     = hb.field(hb.MediumText, desc="Natural language question").required()
        question_vec = hb.field(hb.Vector[EMBEDDING_DIM], desc="Embedding of question for similarity retrieval") \
                          .required() \
                          .store(to="vec", strategy="vector") \
                          .compute(embed, inputs=["question"])
        sql          = hb.field(hb.LongText,   desc="Correct SQL for the question").required()
        tables       = hb.field(hb.Array[hb.ShortText], desc="Tables referenced in the SQL").default([])
        difficulty   = hb.field(hb.ShortText,  desc="easy / medium / hard").default("medium")

    class SynonymEntity(hb.Entity):
        """A user-defined synonym mapping for a table or column."""
        db_id      = hb.field(hb.ShortText, desc="Database name").required() \
                        .store(to="main", strategy="inline") \
                        .store(to="vec", strategy="inline")
        name       = hb.field(hb.ShortText, desc="Unique label for this synonym, used as id seed").required()
        table_name = hb.field(hb.ShortText, desc="Table the synonym applies to").required() \
                        .store(to="main", strategy="inline") \
                        .store(to="vec", strategy="inline")
        col_name   = hb.field(hb.ShortText, desc="Column name, empty string if table-level synonym").default("") \
                        .store(to="main", strategy="inline") \
                        .store(to="vec", strategy="inline")
        synonym    = hb.field(hb.ShortText, desc="Synonym or alias").required()
        # Embed the user's vocabulary rather than the canonical identifier. Semantic
        # retrieval can then find paraphrases while retaining the physical target.
        # Keep a scalar-side copy for HB row hydration and a vector-side search binding.
        # Keep the vector route first: HeavenBase resolves `near` through the first
        # compatible storage binding, while ordinary row hydration still joins from main.
        synonym_vec = hb.field(hb.Vector[EMBEDDING_DIM], desc="Embedding of the synonym phrase for semantic retrieval") \
                         .required() \
                         .store(to="vec", strategy="vector") \
                         .store(to="main", strategy="inline") \
                         .compute(embed, inputs=["synonym"])
        canonical  = hb.field(hb.ShortText, desc="Canonical name this synonym maps to").required()

    class EnumValueEntity(hb.Entity):
        """A distinct categorical value found in a CATEGORICAL column."""
        db_id      = hb.field(hb.ShortText, desc="Database name").required() \
                        .store(to="main", strategy="inline") \
                        .store(to="vec", strategy="inline")
        table_name = hb.field(hb.ShortText, desc="Table name").required() \
                        .store(to="main", strategy="inline") \
                        .store(to="vec", strategy="inline")
        col_name   = hb.field(hb.ShortText, desc="Column name").required() \
                        .store(to="main", strategy="inline") \
                        .store(to="vec", strategy="inline")
        value      = hb.field(hb.ShortText, desc="The distinct cell value").required()
        value_vec  = hb.field(hb.Vector[EMBEDDING_DIM], desc="Embedding of value for semantic search") \
                        .required() \
                        .store(to="vec", strategy="vector") \
                        .compute(embed, inputs=["value"])

    class RuleEntity(hb.Entity):
        """A business rule or domain fact that governs how queries should be interpreted."""
        object_id = hb.field(hb.Identifier, desc="Stable id derived from db_id and title") \
            .compute(hb.utils.hash_id, inputs=["db_id", "title"])
        db_id = hb.field(hb.ShortText, desc="Database this rule applies to").required() \
            .store(to="main", strategy="inline") \
            .store(to="vec", strategy="inline")
        scope = hb.field(
            hb.Categorical["global", "database"],
            desc=(
                "'global' for cross-database rules; 'database' for rules specific "
                "to this row's db_id"
            ),
        ).default("global") \
            .store(to="main", strategy="inline") \
            .store(to="vec", strategy="inline")
        title = hb.field(hb.ShortText, desc="Stable snake_case rule title").required()
        desc = hb.field(hb.MediumText, desc="Reusable rule instruction in natural language").required()
        tags = hb.field(hb.Array[hb.ShortText], desc="Rule facets such as where or groupby") \
            .default([])
        triggers = hb.field(
            hb.Array[hb.ShortText],
            desc="Literal phrases that inject this rule during a conversation",
        ).default([])
        example = hb.field(hb.MediumText, desc="Optional illustrative question; prefer leaving empty") \
            .default("")
        title_vec = hb.field(
            hb.Vector[EMBEDDING_DIM],
            desc="Embedding of the normalized title for semantic retrieval",
        ).required() \
            .store(to="vec", strategy="vector") \
            .store(to="main", strategy="inline") \
            .compute(embed_title, inputs=["title"])
        desc_vec = hb.field(
            hb.Vector[EMBEDDING_DIM],
            desc="Embedding of example + desc for semantic retrieval",
        ).required() \
            .store(to="vec", strategy="vector") \
            .store(to="main", strategy="inline") \
            .compute(embed_rule_desc, inputs=["desc", "example"])
    return {'DatabaseEntity': DatabaseEntity, 'TableEntity': TableEntity, 'ColumnEntity': ColumnEntity, 'ColumnProfileVectorEntity': ColumnProfileVectorEntity, 'ExampleEntity': ExampleEntity, 'SynonymEntity': SynonymEntity, 'EnumValueEntity': EnumValueEntity, 'RuleEntity': RuleEntity}
