classdef GradientDescent < use_cases.BaseOptimizer
    %GRADIENTDESCENT Standard first-order gradient descent.
    %
    %       x(k+1) = x(k) - eta * grad f(x(k))
    %
    %   The update is cheap but ignores curvature. On ill-conditioned
    %   landscapes such as Rosenbrock it zig-zags across the valley and needs
    %   many iterations.
    %
    %   Example
    %   -------
    %       loss = domain.QuadraticLoss();
    %       optimizer = use_cases.GradientDescent(loss, 0.1, 1000, 1e-8);
    %       result = optimizer.optimize([-1.5; 1.5]);
    %
    %   See also use_cases.BaseOptimizer, use_cases.Adam.

    properties (SetAccess = protected)
        Name = "Gradient Descent"   % English name of the optimizer
        LearningRate                % Step size eta > 0
    end

    methods
        function obj = GradientDescent(lossFunction, learningRate, ...
                maxIterations, tolerance)
            %GRADIENTDESCENT Build a gradient descent optimizer.
            %
            %   GradientDescent(lossFunction) uses eta = 1e-3, 1000
            %   iterations and a 1e-8 gradient tolerance.

            if nargin < 2 || isempty(learningRate)
                learningRate = 1e-3;
            end
            if nargin < 3 || isempty(maxIterations)
                maxIterations = 1000;
            end
            if nargin < 4 || isempty(tolerance)
                tolerance = 1e-8;
            end

            obj@use_cases.BaseOptimizer(lossFunction, maxIterations, tolerance);

            if ~isnumeric(learningRate) && ~islogical(learningRate)
                error("GradientDescent:InvalidLearningRate", ...
                    "learningRate must be a finite, positive number.");
            end
            learningRate = double(learningRate);
            if ~isscalar(learningRate) || ~isreal(learningRate) || ...
                    ~isfinite(learningRate) || learningRate <= 0
                error("GradientDescent:InvalidLearningRate", ...
                    "learningRate must be a finite, positive number.");
            end

            obj.LearningRate = learningRate;
        end
    end

    methods (Access = protected)
        function candidate = computeUpdate(obj, parameters, gradient, ~)
            %COMPUTEUPDATE Apply one gradient descent step.
            candidate = parameters - obj.LearningRate * gradient;
        end
    end
end
