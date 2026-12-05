// Power Query (M) for DimModel. Requires a text parameter named DataFolder that points to the
// folder holding the exported CSVs (powerbi/data/ in the repository), ending with a backslash.
let
    Source = Csv.Document(
        File.Contents(DataFolder & "DimModel.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"model_id", type text},
        {"family", type text},
        {"is_primary", type logical}
    }, "en-US")
in
    Typed
