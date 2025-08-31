#Generate tetromino dataset for test and train
import numpy as np
from numpy.typing import ArrayLike
import random

def Tetromino_DS(pos: list[str] = None, img: list[ArrayLike] = None, samples: int = None, equal_class_prob: bool = True, img_noise: ArrayLike = np.zeros(shape = (3,3)), include_negative: bool = False,test_set: bool = False) -> (ArrayLike, ArrayLike):
    """
    Generate a complete Dataset of different Tetrominos.

    Parameters
    ----------
    pos : list[str], optional
        List of desctiptive string to encode the position and type of the Tetromino in the image. 
        The default is None, generating random Trominos.
    img : list[np.typing.ArrayLike], optional
        List of 2-dimensional array as a background of the image on which the Tetromino is encoded. 
        The default is None.
    samples : int, optional
        Ignored if pos is not None or img is not None.
        Number of samples to generate if no list is passed. 
        The default is None.
    equal_class_prob : bool, optional
        Ignored if pos is not None.
        Desides if the random probability of selecting a Tromino, should be based on the two 
        different classes I or L (True), or on the total number of possible orientations (False).
        The default is True.
    img_noise : np.typing.ArrayLike, optional 
        Ignored if img is not None.
        Defines the background including its noise.
        The default is np.zeros(shape = (3,3)).
    include_negative : bool, optional
        Defines if negatives of the Tetrominos should be included.
    test_set : bool, optional
        Ignored if pos is not None.
        If set to True rather than sampling random Tetrominos, every possible Tetromino postion will be generated exactly one time.
        The default is False.

    Returns
    -------
    np.array:
        Containing the generated images
    np.array:
        Containing the corresponding labels

    """
    X = []
    y = []
    
    if test_set:
        pos =  ['LL10', 'LL20', 'Ll00', 'Ll10',
                'LR12', 'LR22', 'Lr02', 'Lr12',
                'lL00', 'lL01', 'll20', 'll21',
                'lR01', 'lR02', 'lr21', 'lr22',
                'TU11', 'TU21', 'TD01', 'TD11',
                'tL11', 'tL12', 'tR10', 'tR11']
        
                
    if pos is None:
        if img is None:               
            
            for _ in range(samples):
                if not np.array_equal(img_noise, np.zeros(shape = (3,3))):
                    img = np.random.randn(3,3) * img_noise
                if include_negative:
                    val = random.choice([-1,1])
                else:
                    val = 1
                tetromino = Tetromino(img = np.copy(img), equal_class_prob = equal_class_prob, val = val)
                X.append(tetromino[0])
                y.append(tetromino[1])
                
        else:
            
            for i in img:
                if include_negative:
                    val = random.choice([-1,1])
                else:
                    val = 1
                tetromino = Tetromino(img = i, equal_class_prob = equal_class_prob, val = val)
                X.append(tetromino[0])
                y.append(tetromino[1])
                
    else:
        if img is None:
            if include_negative:
                for p in pos:
                    tetromino = Tetromino(pos = p, img = np.copy(img_noise), val = 1)
                    X.append(tetromino[0])
                    y.append(tetromino[1])
                    tetromino = Tetromino(pos = p, img = np.copy(img_noise), val = -1)
                    X.append(tetromino[0])
                    y.append(tetromino[1])
                    
            else:
                for p in pos:
                    tetromino = Tetromino(pos = p, img = np.copy(img_noise), val = 1)
                    X.append(tetromino[0])
                    y.append(tetromino[1])
                
        else:
            if include_negative:
                for p, i in zip(pos, img):
                    tetromino = Tetromino(pos = p, img = i, val = 1)
                    X.append(tetromino[0])
                    y.append(tetromino[1])
                    tetromino = Tetromino(pos = p, img = i, val = -1)
                    X.append(tetromino[0])
                    y.append(tetromino[1])

            else:
                for p, i in zip(pos, img):
                    tetromino = Tetromino(pos = p, img = i, val = 1)
                    X.append(tetromino[0])
                    y.append(tetromino[1])
                
    return np.array(X, dtype = np.float32), np.array(y)

def Tetromino(pos: str = None, img: ArrayLike = np.zeros(shape = (3,3)), equal_class_prob: bool = True, val: int = 1) -> ArrayLike:
    """
    Generate a single Tetromino inside the passed img array.

    Parameters
    ----------
    pos : str, optional
        Desctiptive string to encode the position and type of the Tetromino in the image.
        The first symbole encodes the type and orientation of the Tetromino either L (l), R (r) or T (t).
        The following two integers describe a significant point of the Tetromino, i.e. the center point for the L or T shape.
        The default is None, selecting a random Tetromino, possible in a 3 by 3 grid.
    img : np.typing.ArrayLike, optional
        2-dimensional array as a background of the image on which the Tetromino is encoded. 
        The default is np.zeros(shape = (3,3)).
    equal_class_prob : bool, optional
        Ignored if pos is not None.
        Desides if the random probability of selecting a Tetromino, should be based on the two 
        different classes T or L (True), or on the total number of possible orientations (False).
        The default is True.
    val : int, optional
        value to add to the matirx in order to shape a Tetromino

    Returns
    -------
    np.typing.ArrayLike
        Numpy array of equal shape as img, with the same noise and an additional Tetromino encoded on it. 
        
    """
    
    tetromino_pos = ['LL10', 'LL20', 'Ll00', 'Ll10',
                     'LR12', 'LR22', 'Lr02', 'Lr12',
                     'lL00', 'lL01', 'll20', 'll21',
                     'lR01', 'lR02', 'lr21', 'lr22',
                     'TU11', 'TU21', 'TD01', 'TD11',
                     'tL11', 'tL12', 'tR10', 'tR11']

    equal_prob = [0.5/16, 0.5/16, 0.5/16, 0.5/16,
                  0.5/16, 0.5/16, 0.5/16, 0.5/16,
                  0.5/16, 0.5/16, 0.5/16, 0.5/16,
                  0.5/16, 0.5/16, 0.5/16, 0.5/16,
                  0.5/8, 0.5/8, 0.5/8, 0.5/8,
                  0.5/8, 0.5/8, 0.5/8, 0.5/8]
    
    if pos is None:
        if equal_class_prob:
            pos = np.random.choice(tetromino_pos, p=equal_prob)
        else:
            pos = np.random.choice(tetromino_pos)
    if pos[0] == 'T' or pos[0] == 't':
        return Tetromino_T(pos, img, val)
    elif pos[0] == 'L' or pos[0] == 'l':
        return Tetromino_L(pos, img, val)
    else:
        raise Exception('Unknown orientation code for Tetrominos!')
        
def Tetromino_L(pos: str, img: ArrayLike, val: int) -> (ArrayLike, int):
    """
    Generates a single L shaped Tetromino inside the passed image.

    Parameters
    ----------
    pos : str
        Desctiptive string to encode the position and orientation of the L Tetromino in the image.
        The first symbole encodes the orientation of the Tromino either L (l) or R (r).
        The following two integers describe a significant point of the Tetromino, i.e. the 
        center of the L shape Tetromino.
    img : np.typing.ArrayLike
        2-dimensional array as a background of the image on which the Tetromino is encoded. 
    val : int, optional
        value to add to the matirx in order to shape a Tetromino

    Returns
    -------
    np.typing.ArrayLike
        Numpy array of equal shape as img, with the same noise and an additional Tetromino encoded on it. 
        
    int
        Integer label for the classification task, i.e. 1

    """
    try:
        idx = [int(x) for x in list(pos[2:])]
        for i in range(len(idx)):
            if idx[i] >= max(img.shape):
                raise Exception('Position index out of range!')
    except:
        raise Exception('Unknown orientation for L shape Tetromino!')
    if pos[0] == 'L':
        if pos[1] == 'l':
            img[idx[0]][idx[1]] += val
            img[idx[0] + 1][idx[1]] += val
            img[idx[0]][idx[1] + 1] += val
            img[idx[0]][idx[1] + 2] += val
        elif pos[1] == 'L':
            img[idx[0]][idx[1]] += val
            img[idx[0] - 1][idx[1]] += val
            img[idx[0]][idx[1] + 1] += val
            img[idx[0]][idx[1] + 2] += val
        elif pos[1] == 'r':
            img[idx[0]][idx[1]] += val
            img[idx[0] + 1][idx[1]] += val
            img[idx[0]][idx[1] - 1] += val
            img[idx[0]][idx[1] - 2] += val
        elif pos[1] == 'R':
            img[idx[0]][idx[1]] += val
            img[idx[0] - 1][idx[1]] += val
            img[idx[0]][idx[1] - 1] += val
            img[idx[0]][idx[1] - 2] += val
        else:
            raise Exception('Unknown orientation for L shape Tetromino!')
    elif pos[0] == 'l':
        if pos[1] == 'L':
            img[idx[0]][idx[1]] += val
            img[idx[0] + 1][idx[1]] += val
            img[idx[0] + 2][idx[1]] += val
            img[idx[0]][idx[1] + 1] += val
        elif pos[1] == 'l':
            img[idx[0]][idx[1]] += val
            img[idx[0] - 1][idx[1]] += val
            img[idx[0] - 2][idx[1]] += val
            img[idx[0]][idx[1] + 1] += val
        elif pos[1] == 'R':
            img[idx[0]][idx[1]] += val
            img[idx[0] + 1][idx[1]] += val
            img[idx[0] + 2][idx[1]] += val
            img[idx[0]][idx[1] - 1] += val
        elif pos[1] == 'r':
            img[idx[0]][idx[1]] += val
            img[idx[0] - 1][idx[1]] += val
            img[idx[0] - 2][idx[1]] += val
            img[idx[0]][idx[1] - 1] += val
        else:
            raise Exception('Unknown orientation for L shape Tetromino!')
    else:
        raise Exception('Unknown orientation for L shape Tetromino!')
        
    # renormalisation:

    if img.min() < 0:
        img += abs(img.min())
    if img.max() > 1:
        img /= img.max()
    
        
    return img, 1

def Tetromino_T(pos: str, img: ArrayLike, val: int) -> (ArrayLike, int):
    """
    Generates a single T shaped Tetromino inside the passed image.

    Parameters
    ----------
    pos : str
        Desctiptive string to encode the position and orientation of the T Tetromino in the image.
        The first symbole encodes the orientation of the Tromino: T or t.
        The following two integers describe a significant point of the Tetromino, i.e. the center 
        point of the T shape Tetromino.
    img : np.typing.ArrayLike
        2-dimensional array as a background of the image on which the Tetromino is encoded.
    val : int, optional
        value to add to the matirx in order to shape a Tetromino

    Returns
    -------
    np.typing.ArrayLike
        Numpy array of equal shape as img, with the same noise and an additional Tetromino encoded on it. 
    int
        Integer label for the classification task, i.e. 0

    """
    try:
        idx = [int(x) for x in list(pos[2:])]
        for i in range(len(idx)):
            if idx[i] >= max(img.shape):
                raise Exception('Position index out of range!')
    except:
        raise Exception('Unknown orientation for T shape Tetromino!')
    if pos[0] == 'T':
        if pos[1] == 'U':
            img[idx[0]][idx[1]] += val
            img[idx[0] - 1][idx[1]] += val
            img[idx[0]][idx[1] + 1] += val
            img[idx[0]][idx[1] - 1] += val
        elif pos[1] == 'D':
            img[idx[0]][idx[1]] += val
            img[idx[0] + 1][idx[1]] += val
            img[idx[0]][idx[1] + 1] += val
            img[idx[0]][idx[1] - 1] += val
        else:
            raise Exception('Unknown orientation for T shape Tetromino!')
    elif pos[0] == 't':
        if pos[1] == 'L':
            img[idx[0]][idx[1]] += val
            img[idx[0] + 1][idx[1]] += val
            img[idx[0] - 1][idx[1]] += val
            img[idx[0]][idx[1] - 1] += val
        elif pos[1] == 'R':
            img[idx[0]][idx[1]] += val
            img[idx[0] + 1][idx[1]] += val
            img[idx[0] - 1][idx[1]] += val
            img[idx[0]][idx[1] + 1] += val
        else:
            raise Exception('Unknown orientation for T shape Tetromino!')
    else:
        raise Exception('Unknown orientation for T shape Tetromino!')
        
    # renormalisation:
    
    if img.min() < 0:
        img += abs(img.min())
    if img.max() > 1:
        img /= img.max()
    
        
    return img, 0

# full_set=Tetromino_DS(samples=300, img_noise=np.ones(shape = (3,3))*0.1, include_negative=True)