classdef BenchmarkTest < matlab.unittest.TestCase
    %BENCHMARKTEST Fairness and validation checks for benchmark orchestration.
    %
    %   A benchmark is only meaningful when every optimizer runs on the same
    %   loss function from exactly the same starting point. These tests lock
    %   those invariants down and cover the failure modes of the controller.

    methods (Test)
        function runsEveryOptimizerFromTheSameStart(testCase)
            loss = domain.QuadraticLoss();
            start = [-1.5; 1.5];
            controller = use_cases.BenchmarkController( ...
                loss, testCase.optimizerFactories());

            benchmark = controller.run(start);

            testCase.verifyTrue(benchmark.LossFunction == loss);
            testCase.verifyEqual(numel(benchmark.Results), 3);
            testCase.verifyEqual(benchmark.Results{1}.Algorithm, ...
                "Gradient Descent");
            testCase.verifyEqual(benchmark.Results{2}.Algorithm, "Adam");
            testCase.verifyEqual(benchmark.Results{3}.Algorithm, ...
                "Newton-Raphson");

            for index = 1:numel(benchmark.Results)
                result = benchmark.Results{index};
                testCase.verifyEqual(result.LossFunction, loss.Name);
                testCase.verifyEqual(result.InitialParameters, start);
                testCase.verifyEqual(result.Trajectory(:, 1), start);
            end

            testCase.verifyEqual(benchmark.InitialParameters, start);
            testCase.verifyEqual(benchmark.BestResult.Algorithm, ...
                "Newton-Raphson");
        end

        function factoriesAreRecreatedForEachRun(testCase)
            loss = domain.QuadraticLoss();
            start = [-1.5; 1.5];
            controller = use_cases.BenchmarkController(loss, { ...
                @(entry) use_cases.Adam( ...
                    entry, 0.05, 0.9, 0.999, 1e-8, 1000, 1e-8)});

            first = controller.run(start);
            second = controller.run(start);

            testCase.verifyEqual(first.Results{1}.Trajectory, ...
                second.Results{1}.Trajectory, 'AbsTol', 1e-12);
        end

        function rejectsInvalidFactories(testCase)
            loss = domain.QuadraticLoss();
            start = [-1.5; 1.5];

            testCase.verifyError(@() use_cases.BenchmarkController(loss, {}), ...
                'BenchmarkController:InvalidFactories');
            testCase.verifyError(@() use_cases.BenchmarkController( ...
                loss, {"not callable"}), ...
                'BenchmarkController:InvalidFactory');

            invalid = use_cases.BenchmarkController( ...
                loss, {@(entry) "not an optimizer"});
            testCase.verifyError(@() invalid.run(start), ...
                'BenchmarkController:InvalidOptimizer');

            duplicate = use_cases.BenchmarkController(loss, { ...
                @(entry) use_cases.GradientDescent(entry, 1e-3), ...
                @(entry) use_cases.GradientDescent(entry, 1e-2)});
            testCase.verifyError(@() duplicate.run(start), ...
                'BenchmarkController:DuplicateNames');
        end

        function rejectsInvalidStartingPoint(testCase)
            loss = domain.QuadraticLoss();
            controller = use_cases.BenchmarkController( ...
                loss, testCase.optimizerFactories());

            testCase.verifyError(@() controller.run([1.0; 2.0; 3.0]), ...
                'LossFunction:InvalidShape');
            testCase.verifyError(@() controller.run([NaN; 1.0]), ...
                'LossFunction:NonFiniteParameters');
        end

        function benchmarkResultRejectsMismatchedStarts(testCase)
            loss = domain.QuadraticLoss();
            factories = {@(entry) use_cases.NewtonRaphson( ...
                entry, 1.0, 10, 1e-8)};

            first = use_cases.BenchmarkController(loss, factories).run( ...
                [-1.5; 1.5]);
            second = use_cases.BenchmarkController(loss, factories).run( ...
                [-2.0; 2.0]);

            testCase.verifyError(@() use_cases.BenchmarkResult( ...
                loss, first.InitialParameters, second.Results), ...
                'BenchmarkResult:StartMismatch');
        end

        function benchmarkResultRejectsEmptyResults(testCase)
            loss = domain.QuadraticLoss();

            testCase.verifyError(@() use_cases.BenchmarkResult( ...
                loss, [-1.5; 1.5], {}), ...
                'BenchmarkResult:EmptyResults');
        end

        function bestResultHasTheSmallestBestLoss(testCase)
            loss = domain.QuadraticLoss();
            benchmark = use_cases.BenchmarkController( ...
                loss, testCase.optimizerFactories()).run([-1.5; 1.5]);

            bestLosses = cellfun( ...
                @(entry) entry.BestLoss, benchmark.Results);

            testCase.verifyEqual(benchmark.BestResult.BestLoss, ...
                min(bestLosses));
            testCase.verifyEqual(benchmark.BestResult.Algorithm, ...
                "Newton-Raphson");
        end
    end

    methods (Access = private)
        function factories = optimizerFactories(~)
            %OPTIMIZERFACTORIES Fresh optimizers matching the main.m settings.

            factories = { ...
                @(loss) use_cases.GradientDescent( ...
                    loss, 0.1, 1000, 1e-8), ...
                @(loss) use_cases.Adam( ...
                    loss, 0.05, 0.9, 0.999, 1e-8, 1000, 1e-8), ...
                @(loss) use_cases.NewtonRaphson(loss, 1.0, 10, 1e-8)};
        end
    end
end
