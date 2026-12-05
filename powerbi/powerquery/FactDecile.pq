// Power Query (M) for FactDecile. Requires a text parameter named DataFolder that points to the
// folder holding the exported CSVs (powerbi/data/ in the repository), ending with a backslash.
let
    Source = Csv.Document(
        File.Contents(DataFolder & "FactDecile.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"model_id", type text},
        {"split", type text},
        {"decile", Int64.Type},
        {"n", Int64.Type},
        {"defaults", Int64.Type},
        {"mean_pd", type number},
        {"observed_default_rate", type number}
    }, "en-US")
in
    Typed
