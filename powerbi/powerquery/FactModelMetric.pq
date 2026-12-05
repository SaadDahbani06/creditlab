// Power Query (M) for FactModelMetric. Requires a text parameter named DataFolder that points to the
// folder holding the exported CSVs (powerbi/data/ in the repository), ending with a backslash.
let
    Source = Csv.Document(
        File.Contents(DataFolder & "FactModelMetric.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"model_id", type text},
        {"split", type text},
        {"metric", type text},
        {"value", type number}
    }, "en-US")
in
    Typed
