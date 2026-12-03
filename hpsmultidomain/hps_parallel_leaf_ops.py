import os
import torch  # Used for tensor operations with GPU support
import numpy as np  # For numerical operations, especially those related to array manipulation

torch.set_default_dtype(torch.double)  # Ensure all torch tensors are double precision for accuracy

# Utility function to find the largest divisor of 'n' that is smaller or equal to 'div'
def get_nearest_div(n, div):
    """
    Finds the largest divisor of n that is less than or equal to div.
    
    Parameters:
    - n (int): The number to find the divisor for.
    - div (int): The maximum allowed divisor.
    
    Returns:
    - int: The largest divisor of n that does not exceed div.
    """
    while (np.mod(n, div) > 0):
        div -= 1
    return div

# Function to assemble local blocks of the global matrix for a 2D domain
def get_Aloc_2d(p, xxloc, Ds, pdo, box_start, box_end, device):
    """
    Assembles local blocks of the global matrix representing the differential operator in a 2D domain.
    
    Parameters:
    - p (int): The polynomial degree for spectral methods or the discretization parameter for FD.
    - xxloc (tensor): The locations of the grid points.
    - Ds (list of tensors): The differential operators (e.g., derivatives) in matrix form.
    - pdo (object): An object containing the functions for the coefficients of the PDE.
    - box_start, box_end (int): Indices defining the range of boxes to process.
    - device (torch.device): The computation device (CPU or GPU).
    
    Returns:
    - Aloc (tensor): A tensor containing the assembled local blocks of the global matrix.
    """
    nboxes = box_end - box_start  # Number of boxes to process
    Aloc = torch.zeros(nboxes, np.prod(p), np.prod(p), device=device)  # Initialize the tensor for local blocks
    xx_flat = xxloc[box_start:box_end].reshape(nboxes*np.prod(p), 2)  # Flatten the grid points for the given range

    # Accumulate the contributions of each coefficient to the local blocks
    Aloc_acc(p, 2, nboxes, xx_flat, Aloc, pdo.c11, Ds[0], c=-1.)
    Aloc_acc(p, 2, nboxes, xx_flat, Aloc, pdo.c22, Ds[1], c=-1.)
    if pdo.c12 is not None:
        Aloc_acc(p, 2, nboxes, xx_flat, Aloc, pdo.c12, Ds[2], c=-1.)
    if pdo.c1 is not None:
        Aloc_acc(p, 2, nboxes, xx_flat, Aloc, pdo.c1, Ds[3])
    if pdo.c2 is not None:
        Aloc_acc(p, 2, nboxes, xx_flat, Aloc, pdo.c2, Ds[4])
    if pdo.c is not None:
        I = torch.eye(np.prod(p), device=device)
        Aloc_acc(p, 2, nboxes, xx_flat, Aloc, pdo.c, I)
    return Aloc

# Function to assemble local blocks of the global matrix for a 3D domain
def get_Aloc_3d(p, xxloc, Ds, pdo, box_start, box_end, device):
    """
    Assembles local blocks of the global matrix representing the differential operator in a 2D domain.
    
    Parameters:
    - p (int): The polynomial degree for spectral methods or the discretization parameter for FD.
    - xxloc (tensor): The locations of the grid points.
    - Ds (list of tensors): The differential operators (e.g., derivatives) in matrix form.
    - pdo (object): An object containing the functions for the coefficients of the PDE.
    - box_start, box_end (int): Indices defining the range of boxes to process.
    - device (torch.device): The computation device (CPU or GPU).
    
    Returns:
    - Aloc (tensor): A tensor containing the assembled local blocks of the global matrix.
    """
    nboxes = box_end - box_start  # Number of boxes to process
    Aloc = torch.zeros(nboxes, np.prod(p), np.prod(p), device=device)  # Initialize the tensor for local blocks
    xx_flat = xxloc[box_start:box_end].reshape(nboxes*np.prod(p), 3)  # Flatten the grid points for the given range

    # Accumulate the contributions of each coefficient to the local blocks
    Aloc_acc(p, 3, nboxes, xx_flat, Aloc, pdo.c11, Ds[0], c=-1.)
    Aloc_acc(p, 3, nboxes, xx_flat, Aloc, pdo.c22, Ds[1], c=-1.)
    Aloc_acc(p, 3, nboxes, xx_flat, Aloc, pdo.c33, Ds[2], c=-1.)
    if pdo.c12 is not None:
        Aloc_acc(p, 3, nboxes, xx_flat, Aloc, pdo.c12, Ds[3], c=-1.)
    if pdo.c13 is not None:
        Aloc_acc(p, 3, nboxes, xx_flat, Aloc, pdo.c13, Ds[4], c=-1.)
    if pdo.c23 is not None:
        Aloc_acc(p, 3, nboxes, xx_flat, Aloc, pdo.c23, Ds[5], c=-1.)
    if pdo.c1 is not None:
        Aloc_acc(p, 3, nboxes, xx_flat, Aloc, pdo.c1, Ds[6])
    if pdo.c2 is not None:
        Aloc_acc(p, 3, nboxes, xx_flat, Aloc, pdo.c2, Ds[7])
    if pdo.c3 is not None:
        Aloc_acc(p, 3, nboxes, xx_flat, Aloc, pdo.c3, Ds[8])
    if pdo.c is not None:
        I = torch.eye(np.prod(p), device=device)
        Aloc_acc(p, 3, nboxes, xx_flat, Aloc, pdo.c, I)
    return Aloc

# Helper function to accumulate the contribution of each coefficient function to the local blocks
def Aloc_acc(p, d, nboxes, xx_flat, Aloc, func, D, c=1.):
    """
    Accumulates the contribution of a coefficient function to the local blocks of the global matrix.
    
    Parameters:
    - p, d (int): The polynomial degree and the dimensionality of the problem, respectively.
    - nboxes (int): The number of boxes to process.
    - xx_flat (tensor): The flattened locations of the grid points for the given range.
    - Aloc (tensor): The tensor for the local blocks being assembled.
    - func (callable): The coefficient function to be applied.
    - D (tensor): The differential operator matrix related to the coefficient function.
    - c (float): A scaling factor for the coefficient function (default is 1).
    """

    size_f    = np.prod(p)
    f_vals    = func(xx_flat).reshape(nboxes,size_f)
    f_vals    = f_vals[:,:,None]
    f_vals   *= c
    Aloc     += f_vals * D.unsqueeze(0)

    
def form_DtNs(p,d,xxloc,Nx,Nxc,Jx,Jc,Jxreo,Jxun,Ds,Intmap,Intmap_rev,Intmap_unq,pdo,
          box_start,box_end,device,mode,interpolate,data,ff_body_func,ff_body_vec,uu_true):
    args = p,xxloc,Ds,pdo,box_start,box_end
    """
    Do (potentially GPU) operations on PyTorch tensors.
    Modes correspond to different operations: computing DtNs, leaf solves, or redcuing the condensed RHS.
    All tensors should be small enough to fit on the GPU (if using one)
    """

    # We need Aloc:
    if (d == 2):
        Aloc = get_Aloc_2d(*args,device)
    else:
        Aloc = get_Aloc_3d(*args,device)
    Acc = Aloc[:,Jc[:,None],Jc]

    if ff_body_vec is not None:
        ff_body_vec = ff_body_vec.to(device)

    # This one doesn't require Aloc
    if (mode == 'reduce_body'):
        nrhs = 1 # Assuming 1 RHS for now
        body_dtype = ff_body_vec.dtype if ff_body_vec is not None else Acc.dtype
        f_body  = torch.zeros((box_end-box_start),np.prod(p-2),nrhs,device=device,dtype=body_dtype)
        if ff_body_func is not None:
            xx_flat = xxloc[box_start:box_end,Jc].reshape((box_end-box_start)*np.prod(p-2),d)
            tmp = ff_body_func(xx_flat)
            tmp = tmp.reshape(box_end-box_start,np.prod(p-2),nrhs)
            if f_body.dtype != tmp.dtype:
                f_body = f_body.to(tmp.dtype)
            f_body += tmp
        if ff_body_vec is not None:
            f_body_vec_part = ff_body_vec[box_start*np.prod(p):box_end*np.prod(p)].reshape(box_end-box_start,np.prod(p),nrhs)
            if f_body.dtype != f_body_vec_part.dtype:
                f_body = f_body.to(f_body_vec_part.dtype)
            f_body += f_body_vec_part[:,Jc,:]

        if Acc.dtype != f_body.dtype:
            Acc = Acc.to(f_body.dtype)
        Nx_mode = Nx.to(f_body.dtype)
        Nxc_mode = Nxc.to(f_body.dtype)

        if interpolate == False:
            return -Nx_mode[:,Jc].unsqueeze(0) @ torch.linalg.solve(Acc,f_body)
        else:
            return -Intmap_rev.to(f_body.dtype).unsqueeze(0) @ Nxc_mode[:,Jc].unsqueeze(0) @ torch.linalg.solve(Acc,f_body)

    elif (mode == 'build'):
        nrhs = data.shape[-1]
        
        # Slightly different operations depending on if we use Gaussian interpolation or not:
        if interpolate == False:
            S_tmp  = -torch.linalg.solve(Acc, Aloc[:,Jc[:,None],Jx])
            Irep   = torch.eye(Jx.shape[0],device=device).unsqueeze(0).repeat(box_end-box_start,1,1)
            S_full = torch.concat((S_tmp,Irep),dim=1)

            Jtot = torch.hstack((Jc,Jx))
            DtN  = Nx[...,Jtot].unsqueeze(0) @ S_full

        else:
            S_tmp   = -torch.linalg.solve(Acc, Aloc[:,Jc[:,None],Jxun])
            Intmap_repeat = Intmap_unq.unsqueeze(0).repeat(box_end-box_start,1,1)
            S_full        = torch.concat((S_tmp @ Intmap_unq.unsqueeze(0),Intmap_repeat),dim=1) # Applying interpolation to both identity and S
            
            Jtot = torch.hstack((Jc,Jxun))
            DtN  = Nxc[:,Jtot].unsqueeze(0) @ S_full
            DtN  = Intmap_rev.unsqueeze(0) @ DtN
        return DtN
    
    # Solve for the subdomain interiors:
    elif (mode == 'solve'):
        solve_dtype = data.dtype
        if Acc.dtype != solve_dtype:
            Aloc = Aloc.to(solve_dtype)
            Acc = Acc.to(solve_dtype)

        # First we may need to compute the RHS if it has a body load:
        nrhs   = data.shape[-1]
        f_body = torch.zeros(box_end-box_start,Jc.shape[0],nrhs,device=device,dtype=solve_dtype)
        if (ff_body_func is not None):
            xx_flat = xxloc[box_start:box_end,Jc].reshape((box_end-box_start)*np.prod(p-2),d)
            f_body += ff_body_func(xx_flat).reshape(box_end-box_start,np.prod(p-2),nrhs).to(solve_dtype)
        if (ff_body_vec is not None):
            f_body_vec_part = ff_body_vec[box_start*np.prod(p):box_end*np.prod(p)].reshape(box_end-box_start,np.prod(p),nrhs).to(solve_dtype)
            f_body         += f_body_vec_part[:,Jc]
        
        uu_sol = torch.zeros(box_end-box_start,np.prod(p),2*nrhs,device=device,dtype=solve_dtype)
        
        # We use different indexing schemes for dropped corners and Gaussian:
        if interpolate == False:
            uu_sol[:,Jx,:nrhs] = data[box_start:box_end]
            uu_sol[:,Jc,:nrhs] = -Aloc[:,Jc[:,None],Jx] @ data[box_start:box_end]
        else:
            # Need to make this Jxunique:
            uu_sol[:,Jxun,:nrhs] = Intmap_unq.unsqueeze(0) @ data[box_start:box_end]
            uu_sol[:,Jc,:nrhs]   = -Aloc[:,Jc[:,None],Jxun] @ uu_sol[:,Jxun,:nrhs]

        uu_sol[:,Jc,:nrhs]  += f_body    
        uu_sol[:,Jc,:nrhs]   = torch.linalg.solve(Acc, uu_sol[:,Jc,:nrhs])
            
        # calculate residual if there is a true solution available
        if uu_true is None:
            uu_sol[:,Jc,nrhs:] = Aloc[:,Jc] @ uu_sol[...,:nrhs] - f_body
        else:
            uu_sol[:,Jc,nrhs:] = Aloc[:,Jc] @ uu_true[box_start:box_end] - f_body
        return uu_sol
    
# GPU chunk sizing (get_DtN_chunksize): HPS_CHUNK_MEM=reserved (default) sizes
# a chunk from the caching allocator's idle pool, memory_reserved -
# memory_allocated, so it depends on what the process allocated before;
# HPS_CHUNK_MEM=free also counts the device's free memory (mem_get_info).
# HPS_CHUNK_LOG=1 records every chunk size get_DtNs_helper uses in CHUNK_LOG.
CHUNK_MEM = os.environ.get("HPS_CHUNK_MEM", "reserved").lower()
if CHUNK_MEM not in ("reserved", "free"):
    raise ValueError("HPS_CHUNK_MEM must be 'reserved' or 'free', got %r" % CHUNK_MEM)
CHUNK_LOG = [] if os.environ.get("HPS_CHUNK_LOG", "0") != "0" else None


def get_DtN_chunksize(p,d,device,mode):
    """
    Computing leaf solves or DtNs requires significant memory overhead beyond the cost of storing
    the DtNs / solutions themselves. Here the free space on the GPU is computed to determine how many 
    can be done at once without erroring.
    """
    q = np.max(p-2)
    if (device == torch.device('cuda')):
        r = torch.cuda.memory_reserved(0)
        a = torch.cuda.memory_allocated(0)
        f = r-a # in bytes: the caching allocator's idle pool only
        if CHUNK_MEM == 'free':
            # device free memory plus that idle pool (PyTorch can reuse both),
            # with a margin for the per-box estimate below
            f = 0.8 * (torch.cuda.mem_get_info(0)[0] + f)
        #print(f"Available memory for next chunk: {r} - {a} = {f}")
    else:
        f = 10e9 # 10 GB in bytes
    chunk_max = int(f / (4*(q+2)**(2*d) * 8)) # 8 bytes in 64 bits memory
    if d == 3:
        chunk_max = int(f / (((q+2)**6 + q**6 + 12*q**5 + 72*q**4) * 8)) # 8 bytes in 64 bits memory
        if mode=="solve":
            # Need a little extra overhead for Aloc in this case
            chunk_max = int(f / ((2*(q+2)**6 + q**6 + 12*q**5 + 72*q**4) * 8))
        if q >= 14:
            chunk_max = 1
    return np.max([chunk_max, 1])


def store_chunk(buf, nrows, start, chunk, device):
    """
    Writes chunk into rows start: of buf. buf is allocated on first use (nrows rows, the
    chunk's trailing shape and dtype) and widened if a later chunk needs a wider dtype, so
    the result is real unless what was computed is complex. Used for the body-load
    reduction, whose dtype is only known once a chunk has been computed: form_DtNs
    combines the operator's dtype with the body load's.
    """
    if buf is None:
        buf = torch.zeros((nrows,) + tuple(chunk.shape[1:]), device=device, dtype=chunk.dtype)
    elif buf.dtype != chunk.dtype:
        buf = buf.to(torch.promote_types(buf.dtype, chunk.dtype))
    buf[start:start + chunk.shape[0]] = chunk
    return buf


def get_DtNs_helper(p,q,d,xxloc,Nx,Nxc,Jx,Jc,Jxreo,Jxun,Ds,Intmap,Intmap_rev,Intmap_unq,pdo,\
                    box_start,box_end,chunk_init,device,mode,interpolate,data,ff_body_func,ff_body_vec,uu_true):
    """
    Handles the batch scheduling for computing DtNs and leaf solves - designates how many
    are computed at once, and transfers results to CPU as needed.
    """
    nboxes = box_end - box_start
    if d==2:
        size_surface = 2*q[1] + 2*q[0]
    else: #d == 3
        size_surface = 2*q[1]*q[2] + 2*q[0]*q[2] + 2*q[0]*q[1]
    
    if (mode == 'build'):
        DtNs = torch.zeros(nboxes,size_surface,size_surface,device=device)
    elif (mode == 'solve'):
        DtNs = torch.zeros(nboxes,np.prod(p),2*data.shape[-1],device=device,dtype=data.dtype)
    elif (mode == 'reduce_body'):
        DtNs = None # allocated from the first chunk (store_chunk): real unless the body load is complex
    #print("Built zero arrays in helper")
    chunk_size = chunk_init
    args = p,d,xxloc,Nx,Nxc,Jx,Jc,Jxreo,Jxun,Ds,Intmap,Intmap_rev,Intmap_unq,pdo
    chunk_list = torch.zeros(int(nboxes/chunk_init)+100,device=device).int(); 
    box_curr = 0; nchunks = 0

    while(box_curr < nboxes):
        b1 = box_curr + box_start
        b2 = np.min([box_end, b1 + chunk_size])

        tmp = form_DtNs(*args,b1,b2,device,mode,interpolate,data,ff_body_func,ff_body_vec,uu_true)
        
        if mode == 'reduce_body':
            DtNs = store_chunk(DtNs,nboxes,box_curr,tmp,device)
        else:
            DtNs[box_curr:box_curr + chunk_size] = tmp
        box_curr += chunk_size

        chunk_size = get_DtN_chunksize(p,d,device,mode) #np.max([get_DtN_chunksize(p,d,device),chunk_init])
        chunk_list[nchunks] = b2-b1
        if CHUNK_LOG is not None:
            CHUNK_LOG.append((mode, int(b2-b1)))
        nchunks += 1
    return DtNs.cpu(),chunk_list[:nchunks]


# ----------------------------------------------------------------------------
# Constant-coefficient path
# ----------------------------------------------------------------------------
# With constant PDE coefficients every leaf has the same Aloc (all leaves share
# one reference discretization and one size), so A_cc is factored once and the
# leaves enter only as right-hand-side columns. HPS_Multidomain.get_DtNs calls
# get_DtNs_constant instead of get_DtNs_helper when constant_coefficients is set.
# form_DtNs above is left as is: it is the reference this path is tested against.

# bytes of right-hand-side work per chunk of leaves (the factorization is shared)
CONST_CHUNK_BYTES = 5e8


def _cols(X):
    """(nb, m, nrhs) -> (m, nb*nrhs): one column per leaf and right-hand side."""
    return X.permute(1, 0, 2).reshape(X.shape[1], -1)


def _uncols(Y, nb):
    """(m, nb*nrhs) -> (nb, m, nrhs), the inverse of _cols."""
    return Y.reshape(Y.shape[0], nb, -1).permute(1, 0, 2)


def _body_load(p, d, xxloc, Jc, b1, b2, nrhs, dtype, ff_body_func, ff_body_vec):
    """
    Body load at the interior points Jc of leaves b1:b2, shape (nb, nint, nrhs).
    The dtype is promoted to the body load's (a complex load gives a complex result).
    """
    nb = b2 - b1
    nint = int(np.prod(p - 2))
    f = torch.zeros(nb, nint, nrhs, device=xxloc.device, dtype=dtype)
    if ff_body_func is not None:
        tmp = ff_body_func(xxloc[b1:b2, Jc].reshape(nb * nint, d)).reshape(nb, nint, nrhs)
        f = f.to(torch.promote_types(f.dtype, tmp.dtype)) + tmp
    if ff_body_vec is not None:
        P = int(np.prod(p))
        tmp = ff_body_vec[b1 * P:b2 * P].reshape(nb, P, nrhs)[:, Jc]
        f = f.to(torch.promote_types(f.dtype, tmp.dtype)) + tmp
    return f


def get_DtNs_constant(p,q,d,xxloc,Nx,Nxc,Jx,Jc,Jxreo,Jxun,Ds,Intmap,Intmap_rev,Intmap_unq,pdo,\
                      nboxes,device,mode,interpolate,data,ff_body_func,ff_body_vec,uu_true):
    """
    get_DtNs for constant coefficients; same arguments as get_DtNs_helper except that
    nboxes replaces box_start/box_end/chunk_init. Returns, on the host:
    - 'build':       the reference leaf's DtN map, shape (size_ext, size_ext)
    - 'reduce_body': (nboxes, size_ext, 1), as form_DtNs
    - 'solve':       (nboxes, prod(p), 2*nrhs), as form_DtNs (solution, then local residual)
    """
    args = p,d,xxloc,Nx,Nxc,Jx,Jc,Jxreo,Jxun,Ds,Intmap,Intmap_rev,Intmap_unq,pdo
    if mode == 'build':
        # One leaf through the reference code path
        return form_DtNs(*args,0,1,device,'build',interpolate,data,None,None,None)[0].cpu()

    nboxes = int(nboxes)
    P = int(np.prod(p))
    Aloc = (get_Aloc_2d if d == 2 else get_Aloc_3d)(p, xxloc, Ds, pdo, 0, 1, device)[0]
    if ff_body_vec is not None:
        ff_body_vec = ff_body_vec.to(device)

    if mode == 'reduce_body':
        nrhs = 1
        dtype = ff_body_vec.dtype if ff_body_vec is not None else Aloc.dtype
        lu = {}  # factorization per dtype; a complex chunk needs a complex one
        out = None
        per_box = 8 * 4 * (P + Nx.shape[0]) * nrhs
        step = max(1, int(CONST_CHUNK_BYTES // per_box))
        for b1 in range(0, nboxes, step):
            b2 = min(nboxes, b1 + step)
            f = _body_load(p, d, xxloc, Jc, b1, b2, nrhs, dtype, ff_body_func, ff_body_vec)
            if f.dtype not in lu:
                lu[f.dtype] = torch.linalg.lu_factor(Aloc[Jc[:, None], Jc].to(f.dtype))
            W = torch.linalg.lu_solve(*lu[f.dtype], _cols(f))
            if not interpolate:
                h = -(Nx[:, Jc].to(f.dtype) @ W)
            else:
                h = -(Intmap_rev.to(f.dtype) @ (Nxc[:, Jc].to(f.dtype) @ W))
            out = store_chunk(out, nboxes, b1, _uncols(h, b2 - b1).cpu(), torch.device('cpu'))
        return out

    elif mode == 'solve':
        nrhs = data.shape[-1]
        dtype = data.dtype
        Aloc = Aloc.to(dtype)
        LU, piv = torch.linalg.lu_factor(Aloc[Jc[:, None], Jc])
        if not interpolate:
            Jb = Jx
            A_cb = Aloc[Jc[:, None], Jx]
        else:
            Jb = Jxun
            A_cb = Aloc[Jc[:, None], Jxun]
            Intmap_unq = Intmap_unq.to(dtype)
        A_c = Aloc[Jc]
        if uu_true is not None:
            uu_true = uu_true.to(device=device, dtype=dtype)

        out = torch.zeros(nboxes, P, 2 * nrhs, dtype=dtype)
        per_box = 8 * 4 * P * nrhs * (2 if dtype.is_complex else 1)
        step = max(1, int(CONST_CHUNK_BYTES // per_box))
        for b1 in range(0, nboxes, step):
            b2 = min(nboxes, b1 + step)
            nb = b2 - b1
            g = data[b1:b2]
            ub = g if not interpolate else Intmap_unq.unsqueeze(0) @ g
            f = _body_load(p, d, xxloc, Jc, b1, b2, nrhs, dtype, ff_body_func, ff_body_vec).to(dtype)

            u = torch.zeros(nb, P, 2 * nrhs, device=device, dtype=dtype)
            u[:, Jb, :nrhs] = ub
            uc = torch.linalg.lu_solve(LU, piv, _cols(f) - A_cb @ _cols(ub))
            u[:, Jc, :nrhs] = _uncols(uc, nb)
            # local residual, as form_DtNs: against the true solution if one is given
            ur = u[..., :nrhs] if uu_true is None else uu_true[b1:b2]
            u[:, Jc, nrhs:] = _uncols(A_c @ _cols(ur), nb) - f
            out[b1:b2] = u.cpu()
        return out

    raise ValueError("unknown mode %r" % (mode,))
