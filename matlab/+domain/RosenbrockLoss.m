classdef RosenbrockLoss < domain.LossFunction
    %ROSENBROCKLOSS The non-convex Rosenbrock ("banana") function.
    %
    %       f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2
    %
    %   The function has a single stationary point, the global minimum at
    %   (1, 1), but its narrow, curved valley makes first-order methods crawl:
    %   the gradient is tiny along the valley and large across it. This
    %   geometry is the standard stress test for comparing gradient descent,
    %   Adam and Newton-Raphson.
    %
    %   Derivatives
    %   -----------
    %       grad f(x, y) = [ -2*(1 - x) - 400*x*(y - x^2) ;
    %                        200*(y - x^2) ]
    %
    %       grad^2 f(x, y) = [ 2 - 400*y + 1200*x^2 ,  -400*x ;
    %                          -400*x                ,   200   ]
    %
    %   The Hessian is not positive definite everywhere, so the landscape is
    %   non-convex even though the only stationary point is the global
    %   minimum.
    %
    %   Example
    %   -------
    %       loss = domain.RosenbrockLoss();
    %       value = loss.evaluate([0; 0]);
    %       gradient = loss.gradient([0; 0]);
    %
    %   See also domain.QuadraticLoss, domain.LossFunction.

    properties (SetAccess = protected)
        Name = "Rosenbrock Loss"    % English identifier used in logs and tests
        Dimension = 2               % Number of parameters accepted by the function
    end

    methods
        function obj = RosenbrockLoss()
            %ROSENBROCKLOSS Build the standard two-dimensional Rosenbrock loss.

            obj.KnownMinimizer = [1.0; 1.0];
            obj.KnownMinimumValue = 0.0;
        end

        function value = evaluate(obj, parameters)
            %EVALUATE Return the loss value f(x, y) for PARAMETERS.
            vector = obj.validateParameters(parameters);
            x = vector(1);
            y = vector(2);
            value = (1.0 - x)^2 + 100.0 * (y - x^2)^2;
        end

        function vector = gradient(obj, parameters)
            %GRADIENT Return the analytic gradient vector.
            parameters = obj.validateParameters(parameters);
            x = parameters(1);
            y = parameters(2);
            vector = [-2.0 * (1.0 - x) - 400.0 * x * (y - x^2);
                       200.0 * (y - x^2)];
        end

        function matrix = hessian(obj, parameters)
            %HESSIAN Return the analytic Hessian matrix.
            parameters = obj.validateParameters(parameters);
            x = parameters(1);
            y = parameters(2);
            matrix = [2.0 - 400.0 * y + 1200.0 * x^2, -400.0 * x;
                      -400.0 * x,                       200.0];
        end
    end
end
