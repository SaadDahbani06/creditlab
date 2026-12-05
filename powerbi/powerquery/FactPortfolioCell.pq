// Power Query (M) for FactPortfolioCell. Requires a text parameter named DataFolder that points to the
// folder holding the exported CSVs (powerbi/data/ in the repository), ending with a backslash.
let
    Source = Csv.Document(
        File.Contents(DataFolder & "FactPortfolioCell.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"cell_id", Int64.Type},
        {"risk_band_id", Int64.Type},
        {"sep_status", type text},
        {"utilization_band", type text},
        {"limit_band", type text},
        {"accounts", Int64.Type},
        {"observed_defaults", Int64.Type},
        {"pd_sum", type number},
        {"ead_ntd", type number},
        {"expected_loss_ntd", type number},
        {"limit_ntd", type number},
        {"drawn_ntd", type number},
        {"undrawn_ntd", type number},
        {"pd_drawn_sum", type number},
        {"pd_undrawn_sum", type number},
        {"pd_ead_sum", type number}
    }, "en-US")
in
    Typed
