classdef QuadraticLoss < domain.LossFunction
    %QUADRATICLOSS Convex quadratic loss with an adjustable curvature matrix.
    %
    %   The function is defined as
    %
    %       f(x) = 0.5 * (x - c).' * A * (x - c) + k
    %
    %   where A is a symmetric positive definite matrix, c is the center
    %   (global minimizer) and k is a non-negative constant offset.
    %
    %   Derivatives
    %   -----------
    %       grad f(x)   = A * (x - c)
    %       grad^2 f(x) = A
    %
    %   Because the Hessian is constant and positive definite, the loss is
    %   strictly convex and its unique minimum is exactly c. The default
    %   configuration uses A = [3 1; 1 2], c = [1; 1] and k = 0, which shares
    %   its minimizer with RosenbrockLoss.
    %
    %   Example
    %   -------
    %       loss = domain.QuadraticLoss();
    %       value = loss.evaluate([0; 0]);
    %       gradient = loss.gradient([0; 0]);
    %
    %   See also domain.RosenbrockLoss, domain.LossFunction.

    properties (SetAccess = protected)
        Name = "Quadratic Loss"     % English identifier used in logs and tests
        Dimension                   % Number of parameters accepted by the function
    end

    properties (SetAccess = private)
        Matrix                      % Read-only curvature matrix A
        Center                      % Read-only location of the global minimum
        Constant                    % Read-only non-negative additive constant k
    end

    methods
        function obj = QuadraticLoss(matrix, center, constant)
            %QUADRATICLOSS Build a convex quadratic loss.
            %
            %   QuadraticLoss() uses the default landscape.
            %   QuadraticLoss(matrix) sets the curvature matrix A.
            %   QuadraticLoss(matrix, center) also sets the minimizer c.
            %   QuadraticLoss(matrix, center, constant) also sets the offset k.
            %
            %   Passing an empty value for any argument selects its default.

            if nargin < 1 || isempty(matrix)
                matrix = [3.0, 1.0; 1.0, 2.0];
            end
            if nargin < 2 || isempty(center)
                center = [1.0; 1.0];
            end
            if nargin < 3 || isempty(constant)
                constant = 0.0;
            end

            matrix = obj.validateMatrix(matrix);
            center = obj.validateCenter(center, size(matrix, 1));
            constant = obj.validateConstant(constant);

            obj.Matrix = matrix;
            obj.Center = center;
            obj.Constant = constant;
            obj.Dimension = size(matrix, 1);
            obj.IsConvex = true;
            obj.KnownMinimizer = center;
            obj.KnownMinimumValue = constant;
        end

        function value = evaluate(obj, parameters)
            %EVALUATE Return the loss value f(x) for PARAMETERS.
            vector = obj.validateParameters(parameters);
            delta = vector - obj.Center;
            value = 0.5 * (delta.' * obj.Matrix * delta) + obj.Constant;
        end

        function vector = gradient(obj, parameters)
            %GRADIENT Return the gradient vector A * (x - c).
            vector = obj.Matrix * (obj.validateParameters(parameters) - obj.Center);
        end

        function matrix = hessian(obj, parameters)
            %HESSIAN Return the constant Hessian matrix A.
            obj.validateParameters(parameters);
            matrix = obj.Matrix;
        end
    end

    methods (Access = private)
        function matrix = validateMatrix(~, matrix)
            %VALIDATEMATRIX Check that MATRIX is symmetric positive definite.

            if ~isnumeric(matrix) && ~islogical(matrix)
                error("QuadraticLoss:InvalidMatrix", ...
                    "matrix must be numeric, received %s.", class(matrix));
            end

            matrix = double(matrix);

            if isempty(matrix) || ~ismatrix(matrix) || size(matrix, 1) ~= size(matrix, 2)
                error("QuadraticLoss:InvalidMatrix", ...
                    "matrix must be a square two-dimensional array, received size %s.", ...
                    mat2str(size(matrix)));
            end

            if ~isreal(matrix)
                error("QuadraticLoss:InvalidMatrix", ...
                    "matrix must be real.");
            end

            if any(~isfinite(matrix(:)))
                error("QuadraticLoss:NonFiniteMatrix", ...
                    "matrix must contain only finite values.");
            end

            if any(any(abs(matrix - matrix.') > 1e-12))
                error("QuadraticLoss:AsymmetricMatrix", ...
                    "matrix must be symmetric.");
            end

            % Symmetrize before the eigenvalue test so that a matrix which is
            % symmetric only within tolerance cannot produce complex
            % eigenvalues, which would make the comparison below fail.
            eigenvalues = eig((matrix + matrix.') / 2.0);
            if any(eigenvalues <= 0.0)
                error("QuadraticLoss:NotPositiveDefinite", ...
                    "matrix must be positive definite for the loss to be convex; eigenvalues: %s.", ...
                    mat2str(eigenvalues.', 6));
            end
        end

        function center = validateCenter(~, center, dimension)
            %VALIDATECENTER Check that CENTER is a finite vector of DIMENSION.

            if ~isnumeric(center) && ~islogical(center)
                error("QuadraticLoss:InvalidCenter", ...
                    "center must be numeric, received %s.", class(center));
            end

            center = double(center);

            if ~isvector(center) || numel(center) ~= dimension
                error("QuadraticLoss:InvalidCenter", ...
                    "center must have %d elements, received size %s.", ...
                    dimension, mat2str(size(center)));
            end

            center = center(:);

            if ~isreal(center)
                error("QuadraticLoss:InvalidCenter", ...
                    "center must be real.");
            end

            if any(~isfinite(center))
                error("QuadraticLoss:NonFiniteCenter", ...
                    "center must contain only finite values.");
            end
        end

        function constant = validateConstant(~, constant)
            %VALIDATECONSTANT Check that CONSTANT is a finite, non-negative scalar.

            if ~isnumeric(constant) && ~islogical(constant)
                error("QuadraticLoss:InvalidConstant", ...
                    "constant must be numeric, received %s.", class(constant));
            end

            constant = double(constant);

            if ~isscalar(constant) || ~isreal(constant) || ~isfinite(constant)
                error("QuadraticLoss:NonFiniteConstant", ...
                    "constant must be a finite real number.");
            end

            if constant < 0.0
                error("QuadraticLoss:NegativeConstant", ...
                    "constant must be non-negative.");
            end
        end
    end
end
