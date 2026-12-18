from numpy import cos, pi, rot90, zeros
from numpy import abs as np_abs


# Set of functions to create windowing and avoid patch imperfection


def create_hann_windows(x) :

    def hann_pos(i, I) :
        return 0.5 * (1-cos((2*pi*i)/(I-1)))

    window_center  = zeros((x,x))
    window_up      = zeros((x,x))
    window_up_left = zeros((x,x))

    for i in range(x) :
        for j in range(x) :
            window_center[i, j] = hann_pos(i, x) * hann_pos(j, x)

            if i < x//2 :
                window_up[i, j] = hann_pos(j, x)
            else :
                window_up[i, j] = hann_pos(i, x) * hann_pos(j, x)

            if i <= x//2 :
                if j <= x//2 :
                    window_up_left[i, j] = 1
                else :
                    window_up_left[i, j] = hann_pos(j, x)

            else :
                if j < x//2 :
                    window_up_left[i, j] = hann_pos(i, x)
                else :
                    window_up_left[i, j] = hann_pos(i, x) * hann_pos(j, x)

    return window_center, window_up, window_up_left


def create_bartlett_hann_windows(x) :

    def bartlett_hann_pos(i, I) :
        return 0.62 + 0.48*(np_abs(i/I - 0.5)) - 0.38*(cos((2*pi*i)/I))

    window_center  = zeros((x, x))
    window_up      = zeros((x, x))
    window_up_left = zeros((x, x))

    for i in range(x) :
        for j in range(x) :
            window_center[i, j] = bartlett_hann_pos(i, x) * bartlett_hann_pos(j, x)
            
            if i < x//2 :
                window_up[i, j] = bartlett_hann_pos(j, x)
            else :
                window_up[i, j] = bartlett_hann_pos(i, x) * bartlett_hann_pos(j, x)

            if i <= x//2 :
                if j <= x//2 :
                    window_up_left[i, j] = 1
                else :
                    window_up_left[i, j] = bartlett_hann_pos(j, x)

            else :
                if j < x//2 :
                    window_up_left[i, j] = bartlett_hann_pos(i, x)
                else :
                    window_up_left[i, j] = bartlett_hann_pos(i, x) * bartlett_hann_pos(j, x)

    return window_center, window_up, window_up_left


def create_triangular_windows(x) :

    def triangular_pos(i, I) :
        return 1 - abs((2*i)/I - 1)

    window_center  = zeros((x,x))
    window_up      = zeros((x,x))
    window_up_left = zeros((x,x))

    for i in range(x) :
        for j in range(x) :
            window_center[i, j] = triangular_pos(i, x) * triangular_pos(j, x)
            
            if i < x//2 :
                window_up[i, j] = triangular_pos(j, x)
            else :
                window_up[i, j] = triangular_pos(i, x) * triangular_pos(j, x)

            if i <= x//2 :
                if j <= x//2 :
                    window_up_left[i, j] = 1
                else :
                    window_up_left[i, j] = triangular_pos(j, x)

            else :
                if j < x//2 :
                    window_up_left[i, j] = triangular_pos(i, x)
                else :
                    window_up_left[i, j] = triangular_pos(i, x) * triangular_pos(j, x)

    return window_center, window_up, window_up_left


def create_all_windows(list_sizes, window_type='hann') :

    create_windows_functions = {'hann' : create_hann_windows, 'bartlett' : create_bartlett_hann_windows, 'triangular' : create_triangular_windows}

    window_center     = []
    window_up         = []
    window_right      = []
    window_down       = []
    window_left       = []
    window_up_left    = []
    window_up_right   = []
    window_down_right = []
    window_down_left  = []

    for size in list_sizes :
        window_c, window_u, window_u_l = create_windows_functions[window_type](size)

        window_center.append(window_c)
        window_up.append(window_u)
        window_right.append(rot90(window_u, 3))
        window_down.append(rot90(window_u, 2))
        window_left.append(rot90(window_u, 1))
        window_up_left.append(window_u_l)
        window_up_right.append(window_u_l[:,::-1])
        window_down_right.append(window_u_l[::-1,::-1])
        window_down_left.append(window_u_l[::-1,:])

    return window_center, window_up, window_right, window_down, window_left, window_up_left, window_up_right, window_down_right, window_down_left