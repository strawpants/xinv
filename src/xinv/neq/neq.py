## Permissions: See the  xinv  license file https://raw.githubusercontent.com/strawpants/xinv/master/LICENSE
## Copyright (c) 2025 Roelof Rietbroek, rietbroek@utwente.nl


from xinv.core.attrs import ltpl_attrs,sigma0_attrs,N_attrs,rhs_attrs,nobs_attrs,npara_attrs,xinv_tp,x0_attrs,islower
from xinv.core.logging import xinvlogger

import numpy as np
import xarray as xr

def zeros(rhsdims,coords,lower=0,norder='C'):
        
        
        #figure out the shape of the rhs from the provided coordinates
        # rhsshape=[len(coords[dim]) for dim in rhsdims]
        rhsshape=[]
        grpco=None
        for i,dim in enumerate(rhsdims):
            if dim not in coords:
                raise KeyError(f"Coordinate {dim} not found in the provided coordinates")
            if type(coords[dim]) == xr.core.coordinates.Coordinates:
                #Extract correct subcoordinate from the multindex group coordinate
                co=coords[dim][dim]
                grpco=coords[dim]
            else:
                co=coords[dim]
            #Note: We assume that the first dimension is the unknown parameter dimension
            if i== 0 and not "xinv_type" in co.attrs:
                xinvlogger.warning(f"Unknown parameter dimension is assumed to be the first one {rhsdims[0]}")
            elif i==0 and co.attrs["xinv_type"] != xinv_tp.unk_co:
                raise ValueError("The unknown parameter does not correspond to the first dimenion of the right hand side")
            rhsshape.append(len(co))


        #allocate space
        N=([rhsdims[0],rhsdims[0]+'_'],np.zeros([rhsshape[0],rhsshape[0]],order=norder))
        rhs=(rhsdims,np.zeros(rhsshape))
        x0=(rhsdims,np.zeros(rhsshape))

        ltpl=(rhsdims[1:],np.zeros(rhsshape[1:]))
        sigma0=(rhsdims[1:],np.zeros(rhsshape[1:]))
        nobs=(rhsdims[1:],np.zeros(rhsshape[1:],dtype=np.int64))
        npara=(rhsdims[1:],np.zeros(rhsshape[1:],dtype=np.int64))
        
        if grpco is not None:
            dsneq=xr.Dataset(dict(N=N,rhs=rhs,x0=x0,ltpl=ltpl,nobs=nobs,npara=npara,sigma0=sigma0),coords=grpco).assign_coords({ky:co for ky,co in coords.items() if ky != rhsdims[0]})
        else:
            dsneq=xr.Dataset(dict(N=N,rhs=rhs,x0=x0,ltpl=ltpl,nobs=nobs,npara=npara,sigma0=sigma0),coords=coords)
        #add attributes
        dsneq.N.attrs.update(N_attrs(lower))
        dsneq.rhs.attrs.update(rhs_attrs())
        dsneq.x0.attrs.update(x0_attrs())
        dsneq.ltpl.attrs.update(ltpl_attrs('apriori'))
        dsneq.sigma0.attrs.update(sigma0_attrs('apriori'))
        dsneq.nobs.attrs.update(nobs_attrs())
        dsneq.npara.attrs.update(npara_attrs())

        return dsneq


    
def assemble(N=None,rhs=None,x0=None,sigma0=None,ltpl=None,nobs=None,npara=None):
    """
        Assemble a neq normal equation system from separate components
        and make sure the attributes are set correctly
    """

    #figure out dimension names, sizes and coordinates
    unk_dim=None

    #prefer extracting dime,coordinate info from the right hand side
    if rhs is not None:
        unk_dim=rhs.dims[0]
        unk_size=rhs.sizes[unk_dim]
        coords=rhs.coords        
    elif N is not None:
        unk_dim=N.dims[0]
        unk_size=rhs.sizes[unk_dim]
        coords=N.coords
        # note only a single right hand side with zeros assumed
    else:
        raise ValueError("You must specify N, and/or rhs, when calling assemble")

    
    # possibly fallback to zeros if not provided
    unk_dim_=unk_dim+"_"
    if N is None:
        nshape=(unk_size,unk_size)
        N=xr.DataArray(np.zeros(nshape),dims=[unk_dim,unk_dim_])
        lower=0
    else:
        lower=islower(N)

    if rhs is None:
        rhsshape=(unk_size)
        rhs=xr.DataArray(np.zeros(rhsshape),dims=[unk_dim])

    if x0 is None:
        x0=xr.zeros_like(rhs)

    # shape of the auxiliary dimensions
    auxshape=rhs.shape[1:]
    auxdims=rhs.dims[1:]

    if sigma0 is None:
        sigma0=xr.DataArray(np.ones(auxshape),dims=auxdims)

    if ltpl is None:
        ltpl=xr.DataArray(np.zeros(auxshape),dims=auxdims)


    if npara is None:
        npara=unk_size*xr.DataArray(np.ones(auxshape),dims=auxdims)

    if nobs is None:
        nobs=unk_size*xr.DataArray(np.ones(auxshape),dims=auxdims)

    
    dsneq=xr.Dataset(dict(N=N,rhs=rhs,x0=x0,ltpl=ltpl,nobs=nobs,npara=npara,sigma0=sigma0),coords=coords)
    
    
    #add attributes
    dsneq.N.attrs.update(N_attrs(lower))
    dsneq.rhs.attrs.update(rhs_attrs())
    dsneq.x0.attrs.update(x0_attrs())
    dsneq.ltpl.attrs.update(ltpl_attrs('apriori'))
    dsneq.sigma0.attrs.update(sigma0_attrs('apriori'))
    dsneq.nobs.attrs.update(nobs_attrs())
    dsneq.npara.attrs.update(npara_attrs())

    
    return dsneq 
