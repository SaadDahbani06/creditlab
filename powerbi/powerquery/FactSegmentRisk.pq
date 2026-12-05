// Power Query (M) for FactSegmentRisk. Requires a text parameter named DataFolder that points to the
// folder holding the exported CSVs (powerbi/data/ in the repository), ending with a backslash.
let
    Source = Csv.Document(
        File.Contents(DataFolder & "FactSegmentRisk.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"scenario_id", type text},
        {"risk_band_id", Int64.Type},
        {"n_accounts", Int64.Type},
        {"ead_ntd", type number},
        {"expected_loss_ntd", type number},
        {"es_99_contribution_ntd", type number}
    }, "en-US")
in
    Typed
