import torch  # For tensor operations and GPU support
import numpy as np  # Numerical operations, especially for non-tensor computations
import scipy.sparse as sp  # Sparse matrix operations for efficient memory usage
from time import time  # Tracking execution times

# Importing HPS discretization and parallel leaf operations modules
import hpsmultidomain.hps_leaf_disc as hps_disc  
import hpsmultidomain.hps_parallel_leaf_ops as leaf_ops  

# Utility function to create batched meshgrid for tensor operations
def batched_meshgrid(b, npoints, I, J):
    """
    Creates a batched version of the meshgrid function, useful for vectorized operations over batches.
    
    Parameters:
    - b (int): Batch size.
    - npoints (int): Number of points along each axis in the grid.
    - I, J (torch.Tensor): Tensors representing the indices for meshgrid generation, both of shape (b, npoints).
    
    Returns:
    - zz1, zz2 (torch.Tensor): Two tensors representing the meshgrid coordinates, each of shape (b, npoints, npoints).
    """
    # Ensures input shapes are as expected
    assert I.shape[0] == b and I.shape[1] == npoints
    assert J.shape[0] == b and J.shape[1] == npoints
    # Generates the batched meshgrid
    zz1 = torch.repeat_interleave(I, npoints).reshape(b, npoints, npoints)
    zz2 = torch.repeat_interleave(J, npoints).reshape(b, -1, npoints)
    zz2 = torch.transpose(zz2, -1, -2)  # Correcting the orientation
    return zz1, zz2

# Leaf face nodes. Everything downstream of HPS_Multidomain keys off its
# `interpolate` attribute (True for Gauss faces), so this choice is made once here.
#   'auto'      Gauss-Legendre faces if the operator has a mixed second-order term
#               (any of c12, c13, c23 is not None), drop-corner Chebyshev faces otherwise.
#   'gauss'     Gauss-Legendre faces always: q = p-1 nodes per face dimension, leaf data
#               moved to and from the Chebyshev boundary by interpolation (Interp_mat*).
#               No ItI maps or uncondensed assembly; with Neumann faces, needs a Dirichlet
#               face (Domain_Driver._require_neumann_faces_factorizable).
#   'chebyshev' Drop-corner Chebyshev faces always: q = p-2 face-interior nodes. Cannot
#               represent mixed derivatives, so an operator with c12/c13/c23 is refused.
BOUNDARY_NODES = ('auto', 'gauss', 'chebyshev')


def has_mixed_terms(pdo, d):
    """True if any mixed second-order coefficient is present (not None), even if zero."""
    names = ('c12',) if d == 2 else ('c12', 'c13', 'c23')
    return any(getattr(pdo, name, None) is not None for name in names)


def resolve_boundary_nodes(pdo, d, boundary_nodes='auto'):
    """Returns 'gauss' or 'chebyshev' for the requested BOUNDARY_NODES option."""
    choice = str(boundary_nodes).lower()
    if choice not in BOUNDARY_NODES:
        raise ValueError("boundary_nodes must be one of %s, got %r" % (BOUNDARY_NODES, boundary_nodes))
    mixed = has_mixed_terms(pdo, d)
    if choice == 'auto':
        return 'gauss' if mixed else 'chebyshev'
    if choice == 'chebyshev' and mixed:
        raise ValueError("boundary_nodes='chebyshev' (drop-corner faces) cannot discretize mixed "
                         "second-order terms (c12/c13/c23); use 'gauss' or 'auto'.")
    return choice


# Constant-coefficient path. With every PDE coefficient constant, all leaves have
# the same Aloc (they share one reference discretization and one size), so
# get_DtNs factors A_cc once and treats the leaves as right-hand-side columns
# (leaf_ops.get_DtNs_constant), and sparse_mat repeats one DtN map down the diagonal.
#   False   (default) per-leaf path
#   'auto'  constant path if is_constant_pdo finds every coefficient constant
#   True    constant path; raises if a coefficient is not constant
# Constancy is exact equality over all collocation points: pdo.const / pdo.ones
# pass, coefficients of a mapped (curved) geometry do not. Results agree with the
# per-leaf path to round-off, not bit for bit.
CONSTANT_COEFFICIENTS = (False, 'auto', True)
PDO_COEFFS = {2: ('c11', 'c22', 'c12', 'c1', 'c2', 'c'),
              3: ('c11', 'c22', 'c33', 'c12', 'c13', 'c23', 'c1', 'c2', 'c3', 'c')}


def is_constant_pdo(pdo, d, xx, chunk=2**20):
    """True if every coefficient of pdo that is not None takes one value at all rows of xx."""
    for name in PDO_COEFFS[d]:
        func = getattr(pdo, name, None)
        if func is None:
            continue
        ref = None
        for i in range(0, xx.shape[0], chunk):
            vals = torch.as_tensor(func(xx[i:i + chunk])).flatten()
            if ref is None:
                ref = vals[0]
            if not torch.all(vals == ref):
                return False
    return True


def resolve_constant_coefficients(pdo, d, xx, constant_coefficients=False):
    """Returns True if the constant-coefficient path should be used; see CONSTANT_COEFFICIENTS."""
    choice = constant_coefficients
    if isinstance(choice, str):
        choice = {'auto': 'auto', 'true': True, 'false': False}.get(choice.lower(), choice)
    if not (choice is True or choice is False or choice == 'auto'):
        raise ValueError("constant_coefficients must be one of %s, got %r"
                         % (CONSTANT_COEFFICIENTS, constant_coefficients))
    if choice is False:
        return False
    constant = is_constant_pdo(pdo, d, xx)
    if choice is True and not constant:
        raise ValueError("constant_coefficients=True, but a PDE coefficient is not constant over the "
                         "domain (a mapped geometry also gives variable coefficients); use 'auto' or False.")
    return constant


def block_diag_repeat(block, nblocks):
    """
    CSR matrix with nblocks copies of the dense square block on its diagonal; the same
    matrix as sp.kron(sp.identity(nblocks), block) or sp.block_diag([block]*nblocks),
    built by tiling one block's CSR arrays (~5x faster than kron for 1e8-6e8 nonzeros, Dec 2026).
    """
    B = sp.csr_matrix(block)
    m, nnz = B.shape[0], B.nnz
    total = nnz * nblocks
    idx = np.int64 if max(total, m * nblocks) > np.iinfo(np.int32).max else np.int32
    offs = np.arange(nblocks, dtype=idx)
    indptr = np.empty(m * nblocks + 1, dtype=idx)
    indptr[:-1] = (B.indptr[:-1].astype(idx)[None, :] + nnz * offs[:, None]).ravel()
    indptr[-1] = total
    indices = (B.indices.astype(idx)[None, :] + m * offs[:, None]).ravel()
    data = np.tile(B.data, nblocks)
    return sp.csr_matrix((data, indices, indptr), shape=(m * nblocks, m * nblocks), copy=False)


# HPS Multidomain class for handling multidomain discretizations and solutions
class HPS_Multidomain:
    
    def __init__(self, pdo, domain, a, p, d, periodic_bc=False, neumann_faces=(), boundary_nodes='auto',
                 constant_coefficients=False):
        """
        Initializes the HPS multidomain solver with domain information and discretization parameters.
        
        Parameters:
        - pdo: An object representing the partial differential operator.
        - domain (torch.Tensor): The computational domain represented as a tensor.
        - a (float): Characteristic length scale for the domain.
        - p (int): Polynomial degree for spectral methods or discretization parameter.
        - d (int): Spatial dimension of the problem and corresponding discretization
        - periodic_bc (bool): If True, the left/right (x) domain faces are glued together.
        - neumann_faces (tuple of str): 2D only. Domain faces ('x_lo', 'x_hi', 'y_lo', 'y_hi')
          whose points are unknowns held by a single leaf; see I_single in get_unique_inds.
        - boundary_nodes (str): which nodes the leaf faces (and so the interface unknowns) use.
          See BOUNDARY_NODES.
        - constant_coefficients (False, 'auto' or True): use one factorization for all leaves
          when the PDE coefficients are constant. See CONSTANT_COEFFICIENTS.
        """
        self.pdo    = pdo
        self.domain = domain
        self.p      = p
        self.a      = a
        self.d      = d

        self.periodic_bc = periodic_bc
        self.neumann_faces = tuple(neumann_faces)
        if self.neumann_faces and d != 2:
            raise NotImplementedError("neumann_faces is currently supported only for d=2.")
        if set(self.neumann_faces) - {'x_lo', 'x_hi', 'y_lo', 'y_hi'}:
            raise ValueError("unknown face in neumann_faces: %s" % (self.neumann_faces,))
        if periodic_bc and {'x_lo', 'x_hi'} & set(self.neumann_faces):
            raise ValueError("the x faces cannot be both periodic and Neumann.")

        # Face nodes: Gauss-Legendre (interpolate=True, q = p-1 per face dimension) or
        # Chebyshev with corners/edges dropped (interpolate=False, q = p-2).
        self.boundary_nodes = resolve_boundary_nodes(pdo, d, boundary_nodes)
        self.interpolate = (self.boundary_nodes == 'gauss')
        self.q = self.p - 1 if self.interpolate else self.p - 2


        n = (self.domain[:,1] - self.domain[:,0]) / (2*self.a)
        # if n is a numpy array, make it a tensor
        if isinstance(n,np.ndarray):
            n = torch.from_numpy(n)
        n = torch.round(n).int()
        nboxes = torch.prod(n)
        self.n = n; self.nboxes = nboxes
        self.H = hps_disc.HPS_Disc(a,self.p,self.q,d)
        self.hmin = self.H.hmin

        
        #print("Boxes", self.n)
        #print("Total boxes", self.nboxes)
        
        Dtmp  = self.H.Ds
        Ds = 0
        if d==2:
            Ds = torch.stack((torch.tensor(Dtmp.D11), torch.tensor(Dtmp.D22),\
                              torch.tensor(Dtmp.D12),\
                              torch.tensor(Dtmp.D1), torch.tensor(Dtmp.D2)))
        else:
            Ds = torch.stack((torch.tensor(Dtmp.D11), torch.tensor(Dtmp.D22), torch.tensor(Dtmp.D33),\
                              torch.tensor(Dtmp.D12), torch.tensor(Dtmp.D13), torch.tensor(Dtmp.D23),\
                              torch.tensor(Dtmp.D1), torch.tensor(Dtmp.D2), torch.tensor(Dtmp.D3)))
        self.H.Ds = Ds 
        
        Jx = torch.tensor(self.H.JJ.Jx)
        Jxreorder = torch.tensor(self.H.JJ.Jxreorder)
        
        self.grid_xx  = self.get_grid()
        self.grid_ext = self.grid_xx[:,Jxreorder,:].flatten(start_dim=0,end_dim=-2)
        self.gauss_xx = self.get_gaussian_nodes()
        self.gauss_xx = self.gauss_xx.flatten(start_dim=0,end_dim=-2)
        self.I_unique, self.I_copy1, self.I_copy2, self.I_single = self.get_unique_inds()

        # We want xx_ext to be based on Gaussian nodes unless there are no mixed terms:
        self.xx_ext = self.gauss_xx
        if self.interpolate == False:
            self.xx_ext = self.grid_xx[:,Jx,:].flatten(start_dim=0,end_dim=-2)
        self.xx_active = self.xx_ext[self.I_unique,:]
        
        self.xx_tot = self.grid_xx.flatten(start_dim=0,end_dim=-2)
        self.constant_coefficients = resolve_constant_coefficients(pdo, d, self.xx_tot, constant_coefficients)
    
    def sparse_mat(self, device, verbose=False):
        """
        Constructs a sparse matrix representation of the problem on the specified device.
        
        Parameters:
        - device (torch.device): The device (CPU or GPU) for computation.
        - verbose (bool): Flag to enable detailed printouts for debugging or monitoring.
        
        Returns:
        - sp_mat: Sparse matrix representation of the HPS operator.
        - t_dict: Dictionary containing timing information for different parts of the matrix assembly process.
        """
        #print("Building DtNs")
        tic = time()
        if self.constant_coefficients:
            # every leaf has the same DtN map: repeat it down the diagonal, without the
            # dense (nboxes, size_ext, size_ext) host tensor
            DtN_ref = self.get_DtN_reference(device)
            toc_DtN = time() - tic
            tic = time()
            sp_mat = block_diag_repeat(DtN_ref.numpy(), int(self.nboxes))
            toc_csr_scipy = time() - tic
            print("Assembled sparse matrix")
            return sp_mat, dict(toc_DtN=toc_DtN, toc_sparse=toc_csr_scipy)
        DtN_loc = self.get_DtNs(device,'build')
        toc_DtN = time() - tic
        """
        from torch.profiler import profile, record_function, ProfilerActivity
        activities = [ProfilerActivity.CPU]
        if torch.cuda.is_available():
            device_string = 'cuda'
            activities += [ProfilerActivity.CUDA]
        else:
            device_string = 'cpu'
        sort_by_keyword = device_string + "_time_total"
        with profile(activities=activities, record_shapes=True) as prof:
            with record_function("get_DtNs"):
                self.get_DtNs(device,'build')
        print(prof.key_averages(group_by_input_shape=False).table(sort_by=sort_by_keyword, row_limit=12))
        """
        
        tic = time()
        sp_mat = sp.block_diag(DtN_loc)
        sp_mat = sp_mat.tocsr()
        toc_csr_scipy = time() - tic

        print("Assembled sparse matrix")

        t_dict = dict()
        t_dict['toc_DtN'] = toc_DtN
        t_dict['toc_sparse'] = toc_csr_scipy
        return sp_mat,t_dict

    def sparse_mat_uncondensed(self, device, verbose=False):
        """
        Constructs the larger sparse matrix that keeps leaf interior collocation
        unknowns instead of eliminating them locally.
        """
        if self.interpolate:
            raise NotImplementedError("Uncondensed assembly is only supported without interpolation.")

        tic = time()
        xxloc = self.grid_xx.to(device)
        Ds = self.H.Ds.to(device)
        Jc = torch.tensor(self.H.JJ.Jc).to(device)
        Jx = torch.tensor(self.H.JJ.Jx).to(device)
        Nx = torch.tensor(self.H.Nx).to(device)

        nboxes = int(self.nboxes)
        chunk_size = min(16, nboxes)
        blocks = []

        for box_start in range(0, nboxes, chunk_size):
            box_end = min(box_start + chunk_size, nboxes)
            args = (self.p, xxloc, Ds, self.pdo, box_start, box_end, device)
            if self.d == 2:
                Aloc = leaf_ops.get_Aloc_2d(*args)
            else:
                Aloc = leaf_ops.get_Aloc_3d(*args)

            A_cc = Aloc[:, Jc[:, None], Jc]
            A_cx = Aloc[:, Jc[:, None], Jx]
            N_xc = Nx[:, Jc].unsqueeze(0).repeat(box_end - box_start, 1, 1)
            N_xx = Nx[:, Jx].unsqueeze(0).repeat(box_end - box_start, 1, 1)

            Bloc_top = torch.concat((A_cc, A_cx), dim=2)
            Bloc_bot = torch.concat((N_xc, N_xx), dim=2)
            Bloc = torch.concat((Bloc_top, Bloc_bot), dim=1).detach().cpu().numpy()
            blocks.extend(sp.csr_matrix(Bloc[i]) for i in range(Bloc.shape[0]))

        sp_mat = sp.block_diag(blocks, format='csr')
        toc_sparse = time() - tic

        print("Assembled sparse matrix")

        t_dict = dict()
        t_dict['toc_DtN'] = toc_sparse
        t_dict['toc_sparse'] = toc_sparse
        return sp_mat, t_dict
    
    def get_grid(self):
        """
        Generates the computational grid based on the discretization parameters and domain geometry.
        
        Returns:
        - xx (torch.Tensor): Tensor representing the grid points in the computational domain.
        """
        zz = torch.tensor(self.H.zz.T)

        n = self.n
        xx = torch.zeros(self.nboxes, np.prod(self.p), self.d)
        for i in range(n[0]):
            for j in range(n[1]):
                if self.d==2:
                    box   = i*n[1] + j
                    zzloc = zz.clone()
                    zzloc[:,0] += self.a[0] + 2*self.a[0]*i + self.domain[0,0]
                    zzloc[:,1] += self.a[1] + 2*self.a[1]*j + self.domain[1,0]
                    xx[box,:,:] = zzloc
                else:
                    for k in range(n[2]):
                        box   = i*n[1]*n[2] + j*n[2] + k
                        zzloc = zz.clone()
                        zzloc[:,0] += self.a[0] + 2*self.a[0]*i + self.domain[0,0]
                        zzloc[:,1] += self.a[1] + 2*self.a[1]*j + self.domain[1,0]
                        zzloc[:,2] += self.a[2] + 2*self.a[2]*k + self.domain[2,0]
                        xx[box,:,:] = zzloc

        return xx

    def get_gaussian_nodes(self):
        """
        Generates the computational box exteriors based on the discretization parameters and domain geometry.
        
        Returns:
        - xxG (torch.Tensor): Tensor representing the Gaussian grid points of the box surfaces in the computational domain.
        """
        zzG = torch.tensor(self.H.zzG)
        n   = self.n
        if self.d==2:
            size_surface = 2*self.q[1] + 2*self.q[0]
        else: #d == 3
            size_surface = 2*self.q[1]*self.q[2] + 2*self.q[0]*self.q[2] + 2*self.q[0]*self.q[1]

        xxG = torch.zeros(self.nboxes, size_surface, self.d)
        for i in range(n[0]):
            for j in range(n[1]):
                if self.d==2:
                    box   = i*n[1] + j
                    zzloc = zzG.clone()
                    zzloc[:,0] += self.a[0] + 2*self.a[0]*i + self.domain[0,0]
                    zzloc[:,1] += self.a[1] + 2*self.a[1]*j + self.domain[1,0]
                    xxG[box,:,:] = zzloc
                else:
                    for k in range(n[2]):
                        box   = i*n[1]*n[2] + j*n[2] + k
                        zzloc = zzG.clone()
                        zzloc[:,0] += self.a[0] + 2*self.a[0]*i + self.domain[0,0]
                        zzloc[:,1] += self.a[1] + 2*self.a[1]*j + self.domain[1,0]
                        zzloc[:,2] += self.a[2] + 2*self.a[2]*k + self.domain[2,0]
                        xxG[box,:,:] = zzloc

        return xxG
    
    def get_unique_inds(self):
        """
        Identifies unique and duplicated indices for handling boundary conditions and overlaps between subdomains.
        
        Every leaf face point ("box" index) is one of: the first or second copy of an
        interior pair (I_copy1 / I_copy2, aligned so entry k of both is the same physical
        point), a single copy on a Neumann face (I_single), or a single copy on a
        Dirichlet face (eliminated; the rest of I_unique, picked out by Domain_Driver).

        Returns:
        - I_unique, I_copy1, I_copy2 (torch.Tensor): Tensors representing unique and duplicated grid indices.
        - I_single (torch.Tensor): box indices of the points on neumann_faces, ascending; each
          is held by one leaf, so it is in I_unique but has no copy2 partner. Empty in 3D.
        """
        if self.d==2:
            # Assuming gaussian nodes with pxp nodes total
            # FOR NOW we're assuming Chebyshev
            size_face1 = self.q[1]
            size_face2 = self.q[0]
            n0,n1  = self.n

            box_ind = torch.arange(n0*n1*2*(size_face1+size_face2)).reshape(n0,n1,2*(size_face1+size_face2))

            # Keep order in mind: L R D U B F (n0 is LR, n1 is DU, n2 is BF)
            # Unique: 1 copy of every boundary in the model. This will be:
            # ALL down, left, and back faces
            # Right face for the rightmost boxes (on n0) UNLESS we have periodic BC
            # Up face for the upmost boxes (on n1)
            I_unique = box_ind.clone()
            if self.periodic_bc:
                I_unique[:,:,size_face1:2*size_face1] = -1 # Eliminate right edges
            else:
                I_unique[:-1,:,size_face1:2*size_face1] = -1 # Eliminate right edges except rightmost

            I_unique[:,:-1,2*size_face1 + size_face2:2*size_face1 + 2*size_face2] = -1 # Eliminate up edges except upmost
            I_unique = I_unique.flatten()
            I_unique = I_unique[I_unique > -1]

            # For copy 1, we need to eliminate edges that make up domain boundary. This is just:
            # Left faces for all but leftmost boxes (UNLESS we have a periodic domain on the L/R boundary)
            # Down faces for all but downmost boxes
            indices_ru = np.hstack((np.arange(size_face1,2*size_face1),np.arange(2*size_face1 + size_face2, 2*size_face1 + 2*size_face2)))
            I_copy1 = box_ind.clone()
            I_copy1[:,:,indices_ru]              = -1 # Eliminate all right and up faces
            if not self.periodic_bc:
                I_copy1[0,:,:size_face1]          = -1 # Eliminate left faces on left edge if they aren't periodic
            I_copy1[:,0,2*size_face1:2*size_face1 + size_face2] = -1 # Eliminate down faces on down edge
            I_copy1 = I_copy1.flatten()
            I_copy1 = I_copy1[I_copy1 > -1]
            #print("I_copy1 shape is " + str(I_copy1.shape))
            #print(I_copy1)

            # For copy 2, we need to match relative indexing of copy 1 to easily copy from one to the other.
            # We'll do this by copying the correct copy 2 indices to their relative points in copy1,
            # then mimic the eliminations we did in copy1
            I_copy2 = box_ind.clone()

            # Every down index is equal to the up of the preceding box
            I_copy2[:,1:,2*size_face1:2*size_face1 + size_face2] = I_copy2[:,:-1, 2*size_face1 + size_face2:2*size_face1 + 2*size_face2]
            # Every left index is equal to the right of the preceding box
            I_copy2[1:,:,:size_face1] = I_copy2[:-1,:,size_face1:2*size_face1]

            # SPECIAL CASE: if periodic, we need the leftmost domain faces to equal the rightmost:
            if self.periodic_bc:
                I_copy2[0,:,:size_face1] = I_copy2[-1,:,size_face1:2*size_face1]


            I_copy2[:,:,indices_ru]              = -1 # Eliminate all right, up, and front faces
            if not self.periodic_bc:
                I_copy2[0,:,:size_face1]          = -1 # Eliminate left faces on left edge if they aren't periodic
            I_copy2[:,0,2*size_face1:2*size_face1 + size_face2] = -1 # Eliminate down faces on down edge
            I_copy2 = I_copy2.flatten()
            I_copy2 = I_copy2[I_copy2 > -1]

            # Single copies: the faces of the edge boxes that lie on a Neumann face of the domain.
            # Like the Dirichlet faces they are in I_unique but in neither I_copy1 nor I_copy2;
            # unlike them they are unknowns.
            face_slots = {'x_lo': (0,  slice(None), slice(0, size_face1)),
                          'x_hi': (-1, slice(None), slice(size_face1, 2*size_face1)),
                          'y_lo': (slice(None), 0,  slice(2*size_face1, 2*size_face1 + size_face2)),
                          'y_hi': (slice(None), -1, slice(2*size_face1 + size_face2, 2*size_face1 + 2*size_face2))}
            I_single = torch.full_like(box_ind, -1)
            for face in self.neumann_faces:
                I_single[face_slots[face]] = box_ind[face_slots[face]]
            I_single = I_single.flatten()
            I_single = I_single[I_single > -1]
        else:
            # Assuming gaussian nodes with pxp nodes total
            # FOR NOW we're assuming Chebyshev
            size_face1 = self.q[1] * self.q[2]
            size_face2 = self.q[0] * self.q[2]
            size_face3 = self.q[0] * self.q[1]
            n0,n1,n2  = self.n

            box_ind = torch.arange(n0*n1*n2*2*(size_face1+size_face2+size_face3)).reshape(n0,n1,n2,2*(size_face1+size_face2+size_face3))

            # Keep order in mind: L R D U B F (n0 is LR, n1 is DU, n2 is BF)
            # Unique: 1 copy of every boundary in the model. This will be:
            # ALL down, left, and back faces
            # Right face for the rightmost boxes (on n0) UNLESS we have periodic BC
            # Up face for the upmost boxes (on n1)
            # Front face for the frontmost boxes (on n2)
            I_unique = box_ind.clone()
            if self.periodic_bc:
                I_unique[:,:,:,size_face1:2*size_face1] = -1 # Eliminate right edges
            else:
                I_unique[:-1,:,:,size_face1:2*size_face1] = -1 # Eliminate right edges except rightmost

            I_unique[:,:-1,:,2*size_face1+size_face2:2*size_face1+2*size_face2] = -1 # Eliminate up edges except upmost
            I_unique[:,:,:-1,-size_face3:] = -1 # Eliminate front edges except frontmost
            I_unique = I_unique.flatten()
            I_unique = I_unique[I_unique > -1]

            # For copy 1, we need to eliminate edges that make up domain boundary. This is just:
            # Left faces for all but leftmost boxes (UNLESS we have a periodic domain on the L/R boundary)
            # Down faces for all but downmost boxes
            # Back faces for all but backmost boxes
            indices_ruf = np.hstack((np.arange(size_face1,2*size_face1),np.arange(2*size_face1+size_face2,2*size_face1+2*size_face2),np.arange(2*size_face1+2*size_face2+size_face3,2*size_face1+2*size_face2+2*size_face3)))
            I_copy1 = box_ind.clone()
            I_copy1[:,:,:,indices_ruf]             = -1 # Eliminate all right, up, and front faces
            if not self.periodic_bc:
                I_copy1[0,:,:,:size_face1]          = -1 # Eliminate left faces on left edge if they aren't periodic
            I_copy1[:,0,:,2*size_face1:2*size_face1+size_face2] = -1 # Eliminate down faces on down edge
            I_copy1[:,:,0,2*size_face1+2*size_face2:2*size_face1+2*size_face2+size_face3] = -1 # Eliminate back faces on back edge
            I_copy1 = I_copy1.flatten()
            I_copy1 = I_copy1[I_copy1 > -1]
            #print("I_copy1 shape is " + str(I_copy1.shape))
            #print(I_copy1)

            # For copy 2, we need to match relative indexing of copy 1 to easily copy from one to the other.
            # We'll do this by copying the correct copy 2 indices to their relative points in copy1,
            # then mimic the eliminations we did in copy1
            I_copy2 = box_ind.clone()

            # Every back index is equal to the front of the preceding box
            I_copy2[:,:,1:,2*size_face1+2*size_face2:2*size_face1+2*size_face2+size_face3] = I_copy2[:,:,:-1,-size_face3:]
            # Every down index is equal to the up of the preceding box
            I_copy2[:,1:,:,2*size_face1:2*size_face1+size_face2] = I_copy2[:,:-1,:,2*size_face1+size_face2:2*size_face1+2*size_face2]
            # Every left index is equal to the right of the preceding box
            I_copy2[1:,:,:,:size_face1] = I_copy2[:-1,:,:,size_face1:2*size_face1]

            # SPECIAL CASE: if periodic, we need the leftmost domain faces to equal the rightmost:
            if self.periodic_bc:
                I_copy2[0,:,:,:size_face1] = I_copy2[-1,:,:,size_face1:2*size_face1]


            I_copy2[:,:,:,indices_ruf]             = -1 # Eliminate all right, up, and front faces
            if not self.periodic_bc:
                I_copy2[0,:,:,:size_face1]          = -1 # Eliminate left faces on left edge if they aren't periodic
            I_copy2[:,0,:,2*size_face1:2*size_face1+size_face2] = -1 # Eliminate down faces on down edge
            I_copy2[:,:,0,2*size_face1+2*size_face2:2*size_face1+2*size_face2+size_face3] = -1 # Eliminate back faces on back edge
            I_copy2 = I_copy2.flatten()
            I_copy2 = I_copy2[I_copy2 > -1]

            I_single = torch.zeros(0, dtype=box_ind.dtype) # no Neumann faces in 3D yet

        return I_unique,I_copy1,I_copy2,I_single
    
    
    ########################################## DtN multidomain build and solve ###################################
        
    def get_DtNs(self,device,mode='build',data=0,ff_body_func=None,ff_body_vec=None,uu_true=None):
        """
        Organizes and batches linear algebra operations to be run on GPUs.
        Most prominently this is for the assembly of DtN maps used to make the sparse system,
        but it also handles interior leaf solves and the computation of the RHS in some cases.
        """
        p = self.p; q = self.q; nboxes = self.nboxes; d = self.d
        pdo = self.pdo

        if self.d==2:
            size_ext = 2*q[1] + 2*q[0]
        else: #d == 3
            size_ext = 2*q[1]*q[2] + 2*q[0]*q[2] + 2*q[0]*q[1]

        if self.constant_coefficients:
            out = leaf_ops.get_DtNs_constant(*self._leaf_args(device), nboxes, device, mode,
                                             self.interpolate,
                                             data.to(device) if mode == 'solve' else torch.zeros(1, size_ext, 1),
                                             ff_body_func, ff_body_vec, uu_true)
            if mode == 'build':
                # same shape as the per-leaf path: a broadcast view, no copies
                out = out.unsqueeze(0).expand(int(nboxes), -1, -1)
            return out
        
        # For Gaussian we might need p^2, not (p-2)^2:
        if (mode == 'build'):
            DtNs = torch.zeros(nboxes, size_ext, size_ext)
            data = torch.zeros(nboxes, size_ext, 1)
        elif (mode == 'solve'):
            DtNs = torch.zeros(nboxes,np.prod(p),2*data.shape[-1], dtype=data.dtype)
        elif (mode == 'reduce_body'):
            DtNs = None # allocated from the first chunk (leaf_ops.store_chunk): real unless the body load is complex
        
        xxloc = self.grid_xx.to(device)
        Nx    = torch.tensor(self.H.Nx).to(device)
        Nxc   = torch.tensor(self.H.Nxc).to(device)
        Jx    = torch.tensor(self.H.JJ.Jx).to(device)
        Jc    = torch.tensor(self.H.JJ.Jc).to(device)
        Jxreo = torch.tensor(self.H.JJ.Jxreorder).to(device)
        Jxun  = torch.tensor(self.H.JJ.Jxunique).to(device)
        Intmap_rev = torch.tensor(self.H.Interp_mat_reverse).to(device)
        Intmap_unq = torch.tensor(self.H.Interp_mat_unique).to(device)
            
        Intmap = torch.tensor(self.H.Interp_mat).to(device)
        Ds     = self.H.Ds.to(device)
        #print("Copied all required parts to device")
        if (mode =='solve'):
            data = data.to(device)

        args = p,q,d,xxloc,Nx,Nxc,Jx,Jc,Jxreo,Jxun,Ds,Intmap,Intmap_rev,Intmap_unq,pdo
        
        # reserve at most 1GB memory for stored DtNs at a time
        f = 0.8e9 # 1 * 0.8 = 0.8 GB in bytes
        if mode == 'solve':
            chunk_max = int(f / ((np.prod(p))*2*data.shape[-1] * 8)) # Size of leaf solution * # RHS * number of bytes per double
        elif mode == 'reduce_body':
            chunk_max = int(f / (size_ext * 8)) # Size of reduction * number of bytes per double
        else: #if mode == 'build'
            chunk_max = int(f / (size_ext**2 * 8)) # Size of DtN matrix * number of bytes per double
        chunk_size = chunk_max #leaf_ops.get_nearest_div(nboxes,chunk_max)
        
        Aloc_chunkinit = np.min([50,int(nboxes/4)])
        if d==3:
            q_max = max(q)
            Aloc_chunkinit = np.max([int(0.2e9 / ((q_max**6 + 12*q_max**5 + 72*q_max**4) * 8)), 1])

        # TODO: replace this with a while loop, end when index reaches nboxes
        j = 0
        while j < nboxes:
            chunk_size = min(chunk_max, nboxes - j)

            out,Aloc_chunklist = \
            leaf_ops.get_DtNs_helper(*args,j,j+chunk_size, Aloc_chunkinit,device,\
                                    mode,self.interpolate,data,ff_body_func,ff_body_vec,uu_true)
            if mode == 'reduce_body':
                DtNs = leaf_ops.store_chunk(DtNs,int(nboxes),j,out,out.device)
            else:
                DtNs[j:j+chunk_size] = out

            #print("Did chunk " + str(j))
            Aloc_chunkinit = int(Aloc_chunklist[0])
            j += chunk_size
        return DtNs

    def _leaf_args(self, device):
        """The shared reference-leaf operators, on device, in leaf_ops argument order."""
        H = self.H
        return (self.p, self.q, self.d, self.grid_xx.to(device),
                torch.tensor(H.Nx).to(device), torch.tensor(H.Nxc).to(device),
                torch.tensor(H.JJ.Jx).to(device), torch.tensor(H.JJ.Jc).to(device),
                torch.tensor(H.JJ.Jxreorder).to(device), torch.tensor(H.JJ.Jxunique).to(device),
                H.Ds.to(device), torch.tensor(H.Interp_mat).to(device),
                torch.tensor(H.Interp_mat_reverse).to(device), torch.tensor(H.Interp_mat_unique).to(device),
                self.pdo)

    def get_DtN_reference(self, device):
        """The DtN map shared by every leaf (constant_coefficients only), on the host."""
        if not self.constant_coefficients:
            raise ValueError("get_DtN_reference needs constant_coefficients; leaf DtN maps differ otherwise")
        return self.get_DtNs(device, 'build')[0].contiguous()

    # Input: uu_sol on I_unique
    def solve(self,device,uu_sol,ff_body_func=None,ff_body_vec=None,uu_true=None):
        """
        Given the solution to the subdomain boundaries (present in uu_sol), this computes
        the solution on the subdomain interiors. It also does error analysis if a true solution is known.
        """
        nrhs     = uu_sol.shape[-1]
        if self.d==2:
            size_ext = 2*self.q[1] + 2*self.q[0]
        else: #d == 3
            size_ext = 2*self.q[1]*self.q[2] + 2*self.q[0]*self.q[2] + 2*self.q[0]*self.q[1]

        nboxes   = torch.prod(self.n)
        uu_sol   = uu_sol.to(device)
        
        uu_sol_bnd = self.expand_boundary_data(device, uu_sol)
        
        # Compute the subdomain interiors using get_DtNs, then flatten:
        uu_sol_tot  = self.get_DtNs(device,mode='solve',data=uu_sol_bnd,ff_body_func=ff_body_func,ff_body_vec=ff_body_vec,uu_true=uu_true)
        uu_sol_tot  = self.fill_missing_boundary_values(device, uu_sol_tot, uu_sol_bnd)
        uu_sol_flat = uu_sol_tot[...,:nrhs].flatten(start_dim=0,end_dim=-2)

        resvec_blocks = torch.linalg.norm(uu_sol_tot[...,nrhs:])
        res_lochps = torch.max(resvec_blocks).item()
        return uu_sol_flat, res_lochps
    
    def reduce_body(self,device,ff_body_func,ff_body_vec):
        """
        This forms the RHS using the body load. GPUs are used to compute the statically-condensed load
        on the subdomain boundaries more efficiently.
        """
        ff_red = self.get_DtNs(device,mode='reduce_body',ff_body_func=ff_body_func,ff_body_vec=ff_body_vec)
        
        ff_red_flatten = ff_red.flatten(start_dim=0,end_dim=-2)
        ff_red_flatten[self.I_copy1] += ff_red_flatten[self.I_copy2]
        return ff_red_flatten[self.I_unique]

    def expand_boundary_data(self, device, uu_sol):
        """
        Expands unique surface data to one reduced boundary trace per box.
        Every slot is set through I_unique, then the second copy of each interior pair
        from its first; single copies (I_single, Neumann faces) and Dirichlet points
        keep their one value.
        """
        nrhs = uu_sol.shape[-1]
        if self.d == 2:
            size_ext = 2*self.q[1] + 2*self.q[0]
        else:
            size_ext = 2*self.q[1]*self.q[2] + 2*self.q[0]*self.q[2] + 2*self.q[0]*self.q[1]

        nboxes = int(torch.prod(self.n))
        uu_sol = uu_sol.to(device)
        uu_sol_bnd = torch.zeros(nboxes*size_ext, nrhs, device=device, dtype=uu_sol.dtype)
        uu_sol_bnd[self.I_unique] = uu_sol
        uu_sol_bnd[self.I_copy2] = uu_sol_bnd[self.I_copy1]
        return uu_sol_bnd.reshape(nboxes, size_ext, nrhs)

    def fill_missing_boundary_values(self, device, uu_sol_tot, uu_sol_bnd):
        """
        Lifts reduced face data to the full leaf boundary, including the points
        omitted from Jx such as 2D corners and 3D edges/corners.
        """
        if self.interpolate:
            return uu_sol_tot

        # get_DtNs(mode='solve') stages its output on the host, so lift there
        device = uu_sol_tot.device
        uu_sol_bnd = uu_sol_bnd.to(device)
        nrhs = uu_sol_bnd.shape[-1]
        Jx = torch.tensor(self.H.JJ.Jx).to(device)
        Jxun = torch.tensor(self.H.JJ.Jxunique).to(device)
        Intmap_unq = torch.tensor(self.H.Interp_mat_unique).to(device=device, dtype=uu_sol_bnd.dtype)
        uu_sol_tot[:, Jxun, :nrhs] = Intmap_unq.unsqueeze(0) @ uu_sol_bnd
        uu_sol_tot[:, Jx, :nrhs] = uu_sol_bnd
        return uu_sol_tot
