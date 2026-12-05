// Power Query (M) for DimScenario. Requires a text parameter named DataFolder that points to the
// folder holding the exported CSVs (powerbi/data/ in the repository), ending with a backslash.
let
    Source = Csv.Document(
        File.Contents(DataFolder & "DimScenario.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"scenario_id", type text},
        {"sort_order", Int64.Type},
        {"description", type text},
        {"odds_multiplier", type number},
        {"lgd", type number},
        {"rho", type number},
        {"ccf", type number},
        {"drawn_increase", type number},
        {"cure_rate", type number}
    }, "en-US")
in
    Typed
