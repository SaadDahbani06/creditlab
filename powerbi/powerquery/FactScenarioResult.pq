// Power Query (M) for FactScenarioResult. Requires a text parameter named DataFolder that points to the
// folder holding the exported CSVs (powerbi/data/ in the repository), ending with a backslash.
let
    Source = Csv.Document(
        File.Contents(DataFolder & "FactScenarioResult.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"scenario_id", type text},
        {"expected_loss", type number},
        {"var_99", type number},
        {"es_99", type number},
        {"unexpected_loss", type number},
        {"loss_sd", type number},
        {"var_semi_analytic", type number}
    }, "en-US")
in
    Typed
