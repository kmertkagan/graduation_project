classdef Adam < use_cases.BaseOptimizer
    %ADAM Adaptive Moment Estimation (Adam).
    %
    %   Adam keeps an exponentially decaying average of past gradients
    %   (m(k), the first moment) and of past squared gradients (v(k), the
    %   second moment):
    %
    %       m(k) = beta1 * m(k-1) + (1 - beta1) * g(k)
    %       v(k) = beta2 * v(k-1) + (1 - beta2) * g(k).^2
    %
    %       mHat = m(k) / (1 - beta1^k)
    %       vHat = v(k) / (1 - beta2^k)
    %
    %       x(k+1) = x(k) - eta * mHat ./ (sqrt(vHat) + epsilon)
    %
    %   The bias-correction terms make the estimates unbiased during the
    %   first iterations. Per-parameter scaling removes the need for the
    %   Hessian and usually makes Adam far less sensitive to curvature than
    %   plain gradient descent.
    %
    %   Example
    %   -------
    %       loss = domain.RosenbrockLoss();
    %       optimizer = use_cases.Adam(loss, 0.05);
    %       result = optimizer.optimize([-1.5; 1.5]);
    %
    %   See also use_cases.BaseOptimizer, use_cases.GradientDescent.

    properties (SetAccess = protected)
        Name = "Adam"           % English name of the optimizer
        LearningRate            % Base step size eta > 0
        Beta1                   % Decay rate for the first moment, in [0, 1)
        Beta2                   % Decay rate for the second moment, in [0, 1)
        Epsilon                 % Small stabilizer added to the denominator
        FirstMoment             % Current first-moment estimate
        SecondMoment            % Current second-moment estimate
    end

    methods
        function obj = Adam(lossFunction, learningRate, beta1, beta2, ...
                epsilon, maxIterations, tolerance)
            %ADAM Build an Adam optimizer.
            %
            %   Adam(lossFunction) uses eta = 0.05, beta1 = 0.9,
            %   beta2 = 0.999, epsilon = 1e-8, 1000 iterations and a 1e-8
            %   gradient tolerance.

            if nargin < 2 || isempty(learningRate)
                learningRate = 0.05;
            end
            if nargin < 3 || isempty(beta1)
                beta1 = 0.9;
            end
            if nargin < 4 || isempty(beta2)
                beta2 = 0.999;
            end
            if nargin < 5 || isempty(epsilon)
                epsilon = 1e-8;
            end
            if nargin < 6 || isempty(maxIterations)
                maxIterations = 1000;
            end
            if nargin < 7 || isempty(tolerance)
                tolerance = 1e-8;
            end

            obj@use_cases.BaseOptimizer(lossFunction, maxIterations, tolerance);

            if ~isnumeric(learningRate) && ~islogical(learningRate)
                error("Adam:InvalidLearningRate", ...
                    "learningRate must be a finite, positive number.");
            end
            learningRate = double(learningRate);
            if ~isscalar(learningRate) || ~isreal(learningRate) || ...
                    ~isfinite(learningRate) || learningRate <= 0
                error("Adam:InvalidLearningRate", ...
                    "learningRate must be a finite, positive number.");
            end

            if ~isnumeric(beta1) && ~islogical(beta1)
                error("Adam:InvalidBeta1", ...
                    "beta1 must satisfy 0 <= beta1 < 1.");
            end
            if ~isnumeric(beta2) && ~islogical(beta2)
                error("Adam:InvalidBeta2", ...
                    "beta2 must satisfy 0 <= beta2 < 1.");
            end
            beta1 = double(beta1);
            beta2 = double(beta2);
            if ~isscalar(beta1) || ~isreal(beta1) || ~isfinite(beta1) || ...
                    ~(0 <= beta1 && beta1 < 1)
                error("Adam:InvalidBeta1", ...
                    "beta1 must satisfy 0 <= beta1 < 1.");
            end
            if ~isscalar(beta2) || ~isreal(beta2) || ~isfinite(beta2) || ...
                    ~(0 <= beta2 && beta2 < 1)
                error("Adam:InvalidBeta2", ...
                    "beta2 must satisfy 0 <= beta2 < 1.");
            end

            if ~isnumeric(epsilon) && ~islogical(epsilon)
                error("Adam:InvalidEpsilon", ...
                    "epsilon must be a finite, positive number.");
            end
            epsilon = double(epsilon);
            if ~isscalar(epsilon) || ~isreal(epsilon) || ...
                    ~isfinite(epsilon) || epsilon <= 0
                error("Adam:InvalidEpsilon", ...
                    "epsilon must be a finite, positive number.");
            end

            obj.LearningRate = learningRate;
            obj.Beta1 = beta1;
            obj.Beta2 = beta2;
            obj.Epsilon = epsilon;
            obj.FirstMoment = [];
            obj.SecondMoment = [];
        end
    end

    methods (Access = protected)
        function onOptimizationStart(obj, initialParameters)
            %ONOPTIMIZATIONSTART Reset the moment estimates before a new run.
            obj.FirstMoment = zeros(size(initialParameters));
            obj.SecondMoment = zeros(size(initialParameters));
        end

        function candidate = computeUpdate(obj, parameters, gradient, iteration)
            %COMPUTEUPDATE Apply one Adam step with bias correction.
            if isempty(obj.FirstMoment) || isempty(obj.SecondMoment)
                error("Adam:UninitializedState", ...
                    "Adam state was not initialized; call optimize() instead of invoking the update rule directly.");
            end

            obj.FirstMoment = obj.Beta1 * obj.FirstMoment + ...
                (1.0 - obj.Beta1) * gradient;
            obj.SecondMoment = obj.Beta2 * obj.SecondMoment + ...
                (1.0 - obj.Beta2) * (gradient .^ 2);

            firstMomentHat = obj.FirstMoment / (1.0 - obj.Beta1^iteration);
            secondMomentHat = obj.SecondMoment / (1.0 - obj.Beta2^iteration);

            candidate = parameters - obj.LearningRate * firstMomentHat ./ ...
                (sqrt(secondMomentHat) + obj.Epsilon);
        end
    end
end
