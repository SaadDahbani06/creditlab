// Power Query (M) for DimRiskBand. Requires a text parameter named DataFolder that points to the
// folder holding the exported CSVs (powerbi/data/ in the repository), ending with a backslash.
let
    Source = Csv.Document(
        File.Contents(DataFolder & "DimRiskBand.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"risk_band_id", Int64.Type},
        {"pd_low", type number},
        {"pd_high", type number},
        {"label", type text}
    }, "en-US")
in
    Typed
