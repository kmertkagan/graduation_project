classdef PresentationTest < matlab.unittest.TestCase
    %PRESENTATIONTEST Tests for Turkish labels, console output and figures.
    %
    %   The presentation adapters are pure consumers of use-case results, so
    %   these tests build small benchmark objects with the real optimizers and
    %   verify the visible Turkish text and the generated PNG artifacts.

    methods (Test)
        function labelsTranslateNamesAndStatuses(testCase)
            testCase.verifyEqual( ...
                interface_adapters.Labels.lossLabel("Quadratic Loss"), ...
                "Kuadratik Kayıp Fonksiyonu");
            testCase.verifyEqual( ...
                interface_adapters.Labels.lossLabel("Rosenbrock Loss"), ...
                "Rosenbrock Kayıp Fonksiyonu");
            testCase.verifyEqual( ...
                interface_adapters.Labels.algorithmLabel("Gradient Descent"), ...
                "Gradient Descent (GD)");
            testCase.verifyEqual( ...
                interface_adapters.Labels.algorithmLabel("Adam"), "Adam");
            testCase.verifyEqual( ...
                interface_adapters.Labels.algorithmLabel("Newton-Raphson"), ...
                "Newton-Raphson");
            testCase.verifyEqual( ...
                interface_adapters.Labels.statusLabel("CONVERGED"), ...
                "Yakınsadı");
            testCase.verifyEqual( ...
                interface_adapters.Labels.statusLabel("MAX_ITERATIONS"), ...
                "Maks. İterasyon");
            testCase.verifyEqual( ...
                interface_adapters.Labels.statusLabel("DIVERGED"), ...
                "Iraksadı");
            testCase.verifyEqual( ...
                interface_adapters.Labels.statusLabel("FAILED"), ...
                "Başarısız");

            % Unknown identifiers fall back to the original value.
            testCase.verifyEqual( ...
                interface_adapters.Labels.lossLabel("Custom Loss"), ...
                "Custom Loss");
            testCase.verifyEqual( ...
                interface_adapters.Labels.algorithmLabel("Custom Optimizer"), ...
                "Custom Optimizer");
        end

        function consoleReporterPrintsTurkishTable(testCase)
            loss = domain.QuadraticLoss();
            benchmark = use_cases.BenchmarkController(loss, { ...
                @(entry) use_cases.NewtonRaphson(entry, 1.0, 10, 1e-8)}).run( ...
                [-1.5; 1.5]);
            reporter = interface_adapters.ConsoleReporter();

            output = evalc('reporter.printBenchmark(benchmark);');

            testCase.verifySubstring(output, "Kuadratik Kayıp Fonksiyonu");
            testCase.verifySubstring(output, "Başlangıç noktası");
            testCase.verifySubstring(output, "Algoritma");
            testCase.verifySubstring(output, "İterasyon");
            testCase.verifySubstring(output, "Son Hata");
            testCase.verifySubstring(output, "En İyi Hata");
            testCase.verifySubstring(output, "Newton-Raphson");
            testCase.verifySubstring(output, "Yakınsadı");
            testCase.verifySubstring(output, "En düşük hataya ulaşan algoritma");
        end

        function consoleReporterRejectsInvalidBenchmark(testCase)
            reporter = interface_adapters.ConsoleReporter();

            testCase.verifyError( ...
                @() reporter.printBenchmark("not a benchmark"), ...
                'ConsoleReporter:InvalidBenchmark');
        end

        function visualizerRejectsInvalidConfiguration(testCase)
            loss = domain.QuadraticLoss();
            visualizer = interface_adapters.PlotVisualizer(100);
            outputPath = fullfile(tempname, 'figure.png');

            testCase.verifyError(@() interface_adapters.PlotVisualizer(0), ...
                'PlotVisualizer:InvalidDpi');
            testCase.verifyError(@() interface_adapters.PlotVisualizer("200"), ...
                'PlotVisualizer:InvalidDpi');
            testCase.verifyError(@() visualizer.plotLossSurface( ...
                loss, outputPath, [1.0, 1.0], [-1.0, 1.0], []), ...
                'PlotVisualizer:InvalidLimits');
            testCase.verifyError(@() visualizer.plotTrajectories( ...
                "not a benchmark", outputPath, [-1.0, 1.0], [-1.0, 1.0]), ...
                'PlotVisualizer:InvalidBenchmark');
        end

        function visualizerWritesSurfaceAndTrajectoryFigures(testCase)
            loss = domain.QuadraticLoss();
            benchmark = use_cases.BenchmarkController(loss, { ...
                @(entry) use_cases.NewtonRaphson(entry, 1.0, 10, 1e-8)}).run( ...
                [-1.5; 1.5]);
            visualizer = interface_adapters.PlotVisualizer(50);
            outputDirectory = tempname;
            surfacePath = fullfile(outputDirectory, 'yuzey.png');
            trajectoryPath = fullfile(outputDirectory, 'yorunge.png');

            visualizer.plotLossSurface(loss, surfacePath, ...
                [-2.5, 4.5], [-2.5, 4.5], [], 20);
            visualizer.plotTrajectories(benchmark, trajectoryPath, ...
                [-2.5, 4.5], [-2.5, 4.5], 24);

            testCase.verifyTrue(isfile(surfacePath));
            testCase.verifyTrue(isfile(trajectoryPath));
            testCase.verifyGreaterThan(dir(surfacePath).bytes, 0);
            testCase.verifyGreaterThan(dir(trajectoryPath).bytes, 0);

            delete(surfacePath);
            delete(trajectoryPath);
            rmdir(outputDirectory);
        end

        function visualizerWritesConvergenceCurve(testCase)
            loss = domain.RosenbrockLoss();
            benchmark = use_cases.BenchmarkController(loss, { ...
                @(entry) use_cases.NewtonRaphson(entry, 1.0, 20, 1e-8)}).run( ...
                [-1.5; 1.5]);
            visualizer = interface_adapters.PlotVisualizer(50);
            outputDirectory = tempname;
            convergencePath = fullfile(outputDirectory, 'yakinsama.png');

            visualizer.plotConvergenceCurves(benchmark, convergencePath);

            testCase.verifyTrue(isfile(convergencePath));
            testCase.verifyGreaterThan(dir(convergencePath).bytes, 0);

            delete(convergencePath);
            rmdir(outputDirectory);
        end
    end
end
