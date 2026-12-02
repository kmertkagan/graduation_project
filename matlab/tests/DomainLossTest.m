classdef DomainLossTest < matlab.unittest.TestCase
    %DOMAINLOSSTEST Contract and derivative checks for the loss functions.
    %
    %   The analytic gradients and Hessians are compared against central
    %   finite differences, which keeps the derivative formulas honest without
    %   duplicating them in the test code.

    methods (Test)
        function quadraticMetadataAndMinimum(testCase)
            loss = domain.QuadraticLoss();

            testCase.verifyEqual(loss.Name, "Quadratic Loss");
            testCase.verifyEqual(loss.Dimension, 2);
            testCase.verifyTrue(loss.IsConvex);
            testCase.verifyEqual(loss.KnownMinimizer, [1.0; 1.0]);
            testCase.verifyEqual(loss.KnownMinimumValue, 0.0);
            testCase.verifyEqual(loss.evaluate([1.0; 1.0]), 0.0, ...
                'AbsTol', 1e-14);
            testCase.verifyEqual(loss.gradient([1.0; 1.0]), [0.0; 0.0], ...
                'AbsTol', 1e-12);
        end

        function quadraticGradientMatchesFiniteDifferences(testCase)
            loss = domain.QuadraticLoss();
            point = [-1.5; 0.5];

            numerical = testCase.numericalGradient(loss, point, 1e-6);
            testCase.verifyEqual(loss.gradient(point), numerical, ...
                'AbsTol', 1e-5, 'RelTol', 1e-5);
        end

        function quadraticHessianMatchesFiniteDifferences(testCase)
            loss = domain.QuadraticLoss();
            point = [-1.5; 0.5];

            testCase.verifyEqual(loss.hessian(point), [3.0, 1.0; 1.0, 2.0]);
            numerical = testCase.numericalHessian(loss, point, 1e-4);
            testCase.verifyEqual(loss.hessian(point), numerical, ...
                'AbsTol', 1e-6, 'RelTol', 1e-6);
        end

        function quadraticCustomConfiguration(testCase)
            loss = domain.QuadraticLoss( ...
                [4.0, 0.0; 0.0, 1.0], [2.0; -3.0], 1.5);

            testCase.verifyEqual(loss.Dimension, 2);
            testCase.verifyEqual(loss.evaluate([2.0; -3.0]), 1.5, ...
                'AbsTol', 1e-12);
            testCase.verifyEqual(loss.gradient([3.0; -3.0]), [4.0; 0.0], ...
                'AbsTol', 1e-12);
            testCase.verifyEqual(loss.hessian([0.0; 0.0]), ...
                [4.0, 0.0; 0.0, 1.0]);
        end

        function quadraticRejectsInvalidMatrix(testCase)
            testCase.verifyError(@() domain.QuadraticLoss([1.0, 2.0; 0.0, 1.0]), ...
                'QuadraticLoss:AsymmetricMatrix');
            testCase.verifyError(@() domain.QuadraticLoss([1.0, 0.0; 0.0, -1.0]), ...
                'QuadraticLoss:NotPositiveDefinite');
            testCase.verifyError(@() domain.QuadraticLoss([1.0, 0.0, 0.0; 0.0, 1.0, 0.0]), ...
                'QuadraticLoss:InvalidMatrix');
        end

        function quadraticRejectsInvalidConfiguration(testCase)
            testCase.verifyError(@() domain.QuadraticLoss([], [1.0; 2.0; 3.0]), ...
                'QuadraticLoss:InvalidCenter');
            testCase.verifyError(@() domain.QuadraticLoss([], [NaN; 1.0]), ...
                'QuadraticLoss:NonFiniteCenter');
            testCase.verifyError(@() domain.QuadraticLoss([], [], -1.0), ...
                'QuadraticLoss:NegativeConstant');
            testCase.verifyError(@() domain.QuadraticLoss([], [], Inf), ...
                'QuadraticLoss:NonFiniteConstant');
        end

        function quadraticRejectsInvalidParameters(testCase)
            loss = domain.QuadraticLoss();

            testCase.verifyError(@() loss.evaluate([1.0; 2.0; 3.0]), ...
                'LossFunction:InvalidShape');
            testCase.verifyError(@() loss.gradient([1.0; Inf]), ...
                'LossFunction:NonFiniteParameters');
            testCase.verifyError(@() loss.hessian([NaN; 0.0]), ...
                'LossFunction:NonFiniteParameters');
        end

        function rosenbrockMetadataAndMinimum(testCase)
            loss = domain.RosenbrockLoss();

            testCase.verifyEqual(loss.Name, "Rosenbrock Loss");
            testCase.verifyEqual(loss.Dimension, 2);
            testCase.verifyFalse(loss.IsConvex);
            testCase.verifyEqual(loss.KnownMinimizer, [1.0; 1.0]);
            testCase.verifyEqual(loss.KnownMinimumValue, 0.0);
            testCase.verifyEqual(loss.evaluate([1.0; 1.0]), 0.0, ...
                'AbsTol', 1e-14);
            testCase.verifyEqual(loss.gradient([1.0; 1.0]), [0.0; 0.0], ...
                'AbsTol', 1e-12);
        end

        function rosenbrockGradientMatchesFiniteDifferences(testCase)
            loss = domain.RosenbrockLoss();
            point = [-1.2; 1.0];

            numerical = testCase.numericalGradient(loss, point, 1e-6);
            testCase.verifyEqual(loss.gradient(point), numerical, ...
                'AbsTol', 1e-5, 'RelTol', 1e-5);
        end

        function rosenbrockHessianMatchesFiniteDifferences(testCase)
            loss = domain.RosenbrockLoss();
            point = [-1.2; 1.0];

            numerical = testCase.numericalHessian(loss, point, 1e-4);
            testCase.verifyEqual(loss.hessian(point), numerical, ...
                'AbsTol', 1e-3, 'RelTol', 1e-4);
        end

        function rosenbrockHessianIsIndefiniteAwayFromMinimum(testCase)
            loss = domain.RosenbrockLoss();
            hessian = loss.hessian([0.0; 2.0]);
            eigenvalues = eig((hessian + hessian.') / 2.0);

            testCase.verifyLessThan(min(eigenvalues), 0.0);
        end

        function rosenbrockHessianIsPositiveDefiniteAtMinimum(testCase)
            loss = domain.RosenbrockLoss();
            hessian = loss.hessian(loss.KnownMinimizer);
            eigenvalues = eig((hessian + hessian.') / 2.0);

            testCase.verifyTrue(all(eigenvalues > 0.0));
        end

        function rosenbrockRejectsInvalidParameters(testCase)
            loss = domain.RosenbrockLoss();

            testCase.verifyError(@() loss.evaluate([1.0]), ...
                'LossFunction:InvalidShape');
            testCase.verifyError(@() loss.gradient([1.0; 2.0; 3.0]), ...
                'LossFunction:InvalidShape');
            testCase.verifyError(@() loss.hessian([NaN; 1.0]), ...
                'LossFunction:NonFiniteParameters');
        end
    end

    methods (Access = private)
        function gradient = numericalGradient(~, loss, point, step)
            %NUMERICALGRADIENT Central finite differences of the loss value.

            gradient = zeros(size(point));
            for index = 1:numel(point)
                offset = zeros(size(point));
                offset(index) = step;
                gradient(index) = (loss.evaluate(point + offset) - ...
                    loss.evaluate(point - offset)) / (2.0 * step);
            end
        end

        function hessian = numericalHessian(~, loss, point, step)
            %NUMERICALHESSIAN Central differences of the analytic gradient.

            dimension = numel(point);
            hessian = zeros(dimension, dimension);
            for index = 1:dimension
                offset = zeros(size(point));
                offset(index) = step;
                hessian(:, index) = (loss.gradient(point + offset) - ...
                    loss.gradient(point - offset)) / (2.0 * step);
            end
        end
    end
end
