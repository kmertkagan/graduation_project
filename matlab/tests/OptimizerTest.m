classdef OptimizerTest < matlab.unittest.TestCase
    %OPTIMIZERTEST Convergence, contract and validation checks for optimizers.
    %
    %   The tests run the three algorithms on both landscapes with the same
    %   hyperparameters used by main.m, so they also guard the numerical
    %   parity with the Python reference implementation.

    methods (Test)
        function quadraticGradientDescentConverges(testCase)
            loss = domain.QuadraticLoss();
            start = [-1.5; 1.5];
            optimizer = use_cases.GradientDescent(loss, 0.1, 1000, 1e-8);

            result = optimizer.optimize(start);

            testCase.verifyTrue(result.Converged);
            testCase.verifyEqual(result.FinalParameters, [1.0; 1.0], ...
                'AbsTol', 1e-5);
            testCase.verifyGreaterThan(result.Iterations, 0);
            % Near machine precision a rounding step can be marginally
            % positive, so allow a tiny slack while still catching real
            % non-monotonic behaviour.
            testCase.verifyTrue(all(diff(result.LossHistory) <= 1e-12));
            testCase.verifyResultContract(result, optimizer, loss, start);
        end

        function quadraticAdamConvergesAndRestartsCleanly(testCase)
            loss = domain.QuadraticLoss();
            start = [-1.5; 1.5];
            optimizer = use_cases.Adam( ...
                loss, 0.05, 0.9, 0.999, 1e-8, 2000, 1e-8);

            first = optimizer.optimize(start);
            second = optimizer.optimize(start);

            testCase.verifyTrue(first.Converged);
            testCase.verifyEqual(first.FinalParameters, [1.0; 1.0], ...
                'AbsTol', 1e-5);
            testCase.verifyEqual(first.Trajectory, second.Trajectory, ...
                'AbsTol', 1e-12);
            testCase.verifyResultContract(first, optimizer, loss, start);
        end

        function quadraticNewtonSolvesInOneStep(testCase)
            loss = domain.QuadraticLoss();
            start = [-1.5; 1.5];
            optimizer = use_cases.NewtonRaphson(loss, 1.0, 10, 1e-8);

            result = optimizer.optimize(start);

            testCase.verifyTrue(result.Converged);
            testCase.verifyEqual(result.Iterations, 1);
            testCase.verifyEqual(result.FinalParameters, [1.0; 1.0], ...
                'AbsTol', 1e-12);
            testCase.verifyEqual(result.FinalLoss, 0.0, 'AbsTol', 1e-12);
            testCase.verifyResultContract(result, optimizer, loss, start);
        end

        function maxIterationsStatusAndHistory(testCase)
            loss = domain.QuadraticLoss();
            start = [-1.5; 1.5];
            optimizer = use_cases.GradientDescent(loss, 0.01, 5, 0.0);

            result = optimizer.optimize(start);

            testCase.verifyEqual(result.Status, ...
                use_cases.OptimizationResult.MAX_ITERATIONS);
            testCase.verifyEqual(result.Iterations, 5);
            testCase.verifySize(result.Trajectory, [2, 6]);
            testCase.verifyEqual(numel(result.LossHistory), 6);
        end

        function divergentRunIsReportedWithoutRaising(testCase)
            loss = domain.QuadraticLoss();
            optimizer = use_cases.GradientDescent(loss, 1000.0, 100, 0.0);

            result = optimizer.optimize([-1.5; 1.5]);

            testCase.verifyEqual(result.Status, ...
                use_cases.OptimizationResult.DIVERGED);
            testCase.verifyLessThan(result.Iterations, 100);
            testCase.verifyTrue(all(isfinite(result.Trajectory(:))));
            testCase.verifyTrue(all(isfinite(result.LossHistory)));
        end

        function rosenbrockNewtonConvergesInFewIterations(testCase)
            loss = domain.RosenbrockLoss();
            start = [-1.5; 1.5];
            optimizer = use_cases.NewtonRaphson(loss, 1.0, 100, 1e-8);

            result = optimizer.optimize(start);

            testCase.verifyTrue(result.Converged);
            testCase.verifyLessThan(result.Iterations, 20);
            testCase.verifyLessThan(result.FinalLoss, 1e-10);
            testCase.verifyEqual(result.FinalParameters, [1.0; 1.0], ...
                'AbsTol', 1e-5);
        end

        function rosenbrockAdamNavigatesTheValley(testCase)
            loss = domain.RosenbrockLoss();
            start = [-1.5; 1.5];
            optimizer = use_cases.Adam( ...
                loss, 0.05, 0.9, 0.999, 1e-8, 5000, 1e-8);

            result = optimizer.optimize(start);

            testCase.verifyTrue(result.Converged);
            testCase.verifyLessThan(result.BestLoss, 1e-10);
            testCase.verifyEqual(result.BestParameters, [1.0; 1.0], ...
                'AbsTol', 1e-4);
        end

        function rosenbrockGradientDescentImprovesSlowly(testCase)
            loss = domain.RosenbrockLoss();
            start = [-1.5; 1.5];
            optimizer = use_cases.GradientDescent(loss, 2e-3, 5000, 1e-8);

            result = optimizer.optimize(start);

            testCase.verifyLessThan(result.BestLoss, result.InitialLoss);
            testCase.verifyLessThan(result.BestLoss, 1e-2);
            testCase.verifyGreaterThan(result.Iterations, 100);
        end

        function rejectsInvalidLearningRates(testCase)
            loss = domain.QuadraticLoss();
            cases = { ...
                @() use_cases.GradientDescent(loss, 0.0), ...
                @() use_cases.Adam(loss, 0.0), ...
                @() use_cases.NewtonRaphson(loss, 0.0)};
            identifiers = { ...
                'GradientDescent:InvalidLearningRate', ...
                'Adam:InvalidLearningRate', ...
                'NewtonRaphson:InvalidLearningRate'};
            for index = 1:numel(cases)
                testCase.verifyError(cases{index}, identifiers{index});
            end

            nanCases = { ...
                @() use_cases.GradientDescent(loss, NaN), ...
                @() use_cases.Adam(loss, NaN), ...
                @() use_cases.NewtonRaphson(loss, NaN)};
            for index = 1:numel(nanCases)
                testCase.verifyError(nanCases{index}, identifiers{index});
            end
        end

        function rejectsInvalidAdamHyperparameters(testCase)
            loss = domain.QuadraticLoss();

            testCase.verifyError(@() use_cases.Adam(loss, 0.05, 1.0), ...
                'Adam:InvalidBeta1');
            testCase.verifyError(@() use_cases.Adam(loss, 0.05, 0.9, -0.1), ...
                'Adam:InvalidBeta2');
            testCase.verifyError(@() use_cases.Adam( ...
                loss, 0.05, 0.9, 0.999, 0.0), 'Adam:InvalidEpsilon');
        end

        function rejectsInvalidCommonSettings(testCase)
            loss = domain.QuadraticLoss();

            testCase.verifyError(@() use_cases.GradientDescent(loss, 1e-3, 0), ...
                'BaseOptimizer:InvalidMaxIterations');
            testCase.verifyError(@() use_cases.GradientDescent( ...
                loss, 1e-3, 1000, -1.0), 'BaseOptimizer:InvalidTolerance');
            testCase.verifyError(@() use_cases.GradientDescent(loss, 1e-3, 2.5), ...
                'BaseOptimizer:InvalidMaxIterations');
            testCase.verifyError(@() use_cases.GradientDescent( ...
                "not a loss function"), 'BaseOptimizer:InvalidLossFunction');
        end

        function singularHessianIsReportedAsFailure(testCase)
            optimizer = use_cases.NewtonRaphson( ...
                SingularHessianLoss(), 1.0, 5, 0.0);

            result = optimizer.optimize([0.0; 0.0]);

            testCase.verifyEqual(result.Status, ...
                use_cases.OptimizationResult.FAILED);
            testCase.verifySubstring(result.StopReason, "singular");
            testCase.verifyEqual(result.Iterations, 0);
        end

        function rejectsInvalidStartingPoint(testCase)
            optimizer = use_cases.GradientDescent( ...
                domain.QuadraticLoss(), 0.1, 10, 1e-8);

            testCase.verifyError(@() optimizer.optimize([1.0; 2.0; 3.0]), ...
                'LossFunction:InvalidShape');
            testCase.verifyError(@() optimizer.optimize([NaN; 1.0]), ...
                'LossFunction:NonFiniteParameters');
        end
    end

    methods (Access = private)
        function verifyResultContract(testCase, result, optimizer, loss, start)
            %VERIFYRESULTCONTRACT Check the invariants shared by every run.

            testCase.verifyEqual(result.Algorithm, optimizer.Name);
            testCase.verifyEqual(result.LossFunction, loss.Name);
            testCase.verifyEqual(result.Iterations, ...
                size(result.Trajectory, 2) - 1);
            testCase.verifyEqual(numel(result.LossHistory), ...
                size(result.Trajectory, 2));
            testCase.verifyEqual(result.InitialParameters, start);
            testCase.verifyEqual(result.FinalParameters, ...
                result.Trajectory(:, end));
            testCase.verifyEqual(result.InitialLoss, loss.evaluate(start));
            testCase.verifyEqual(result.FinalLoss, result.LossHistory(end));
            testCase.verifyEqual(result.BestLoss, min(result.LossHistory));
            testCase.verifyLessThanOrEqual(result.BestLoss, result.FinalLoss);
            testCase.verifyGreaterThanOrEqual(result.ElapsedSeconds, 0.0);
            testCase.verifyGreaterThanOrEqual(result.CpuSeconds, 0.0);
        end
    end
end
