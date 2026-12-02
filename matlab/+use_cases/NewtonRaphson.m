classdef NewtonRaphson < use_cases.BaseOptimizer
    %NEWTONRAPHSON Second-order Newton-Raphson method.
    %
    %       x(k+1) = x(k) - eta * inv(grad^2 f(x(k))) * grad f(x(k))
    %
    %   For a quadratic loss with eta = 1 the method reaches the exact
    %   minimum in a single step. On general non-convex losses the Hessian may
    %   be singular or indefinite, so the method can overshoot or diverge; that
    %   fragility is part of the comparison rather than something this class
    %   hides via a line search.
    %
    %   The inverse is computed explicitly with INV, which is O(n^3) and
    %   becomes prohibitively expensive for large parameter counts. A singular
    %   or numerically singular Hessian raises use_cases.OptimizationError so
    %   that the run terminates as FAILED instead of crashing the benchmark.
    %
    %   Example
    %   -------
    %       loss = domain.QuadraticLoss();
    %       optimizer = use_cases.NewtonRaphson(loss, 1.0, 100, 1e-8);
    %       result = optimizer.optimize([-1.5; 1.5]);
    %
    %   See also use_cases.BaseOptimizer, use_cases.GradientDescent.

    properties (SetAccess = protected)
        Name = "Newton-Raphson"     % English name of the optimizer
        LearningRate                % Newton step multiplier eta > 0
    end

    methods
        function obj = NewtonRaphson(lossFunction, learningRate, ...
                maxIterations, tolerance)
            %NEWTONRAPHSON Build a Newton-Raphson optimizer.
            %
            %   NewtonRaphson(lossFunction) uses eta = 1.0 (the pure method),
            %   100 iterations and a 1e-8 gradient tolerance.

            if nargin < 2 || isempty(learningRate)
                learningRate = 1.0;
            end
            if nargin < 3 || isempty(maxIterations)
                maxIterations = 100;
            end
            if nargin < 4 || isempty(tolerance)
                tolerance = 1e-8;
            end

            obj@use_cases.BaseOptimizer(lossFunction, maxIterations, tolerance);

            if ~isnumeric(learningRate) && ~islogical(learningRate)
                error("NewtonRaphson:InvalidLearningRate", ...
                    "learningRate must be a finite, positive number.");
            end
            learningRate = double(learningRate);
            if ~isscalar(learningRate) || ~isreal(learningRate) || ...
                    ~isfinite(learningRate) || learningRate <= 0
                error("NewtonRaphson:InvalidLearningRate", ...
                    "learningRate must be a finite, positive number.");
            end

            obj.LearningRate = learningRate;
        end
    end

    methods (Access = protected)
        function candidate = computeUpdate(obj, parameters, gradient, ~)
            %COMPUTEUPDATE Apply one Newton-Raphson step.

            hessian = obj.LossFunction.hessian(parameters);

            if any(~isfinite(hessian(:)))
                throw(use_cases.OptimizationError(sprintf( ...
                    "Hessian matrix contains non-finite values at parameters %s.", ...
                    mat2str(parameters.', 6))));
            end

            reciprocalCondition = rcond(hessian);
            if ~isfinite(reciprocalCondition) || reciprocalCondition <= eps
                throw(use_cases.OptimizationError(sprintf( ...
                    "Hessian matrix is singular or too ill-conditioned at parameters %s (rcond = %.3e).", ...
                    mat2str(parameters.', 6), reciprocalCondition)));
            end

            % INV warns for singular or badly scaled matrices; the condition
            % above already handles those cases, so the warnings are muted
            % locally and the previous state is restored immediately.
            singularState = warning('off', 'MATLAB:singularMatrix');
            nearlyState = warning('off', 'MATLAB:nearlySingularMatrix');
            hessianInverse = inv(hessian);
            warning(singularState);
            warning(nearlyState);

            candidate = parameters - obj.LearningRate * (hessianInverse * gradient);
        end
    end
end
