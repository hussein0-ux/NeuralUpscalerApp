package com.neuralupscaler.app

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TilePolicyTest
{
	@Test fun x2ModelOn1080pIsOneTile() = assertTrue(TilePolicy.singleTileEnough(1920, 1080, 1280, 720, 2))
	@Test fun x4ModelOn1080pIsOneTile() = assertTrue(TilePolicy.singleTileEnough(1920, 1080, 640, 360, 4))
	@Test fun oneToOneModelOn1080pStillTiles() = assertFalse(TilePolicy.singleTileEnough(1920, 1080, 1280, 720, 1))
	@Test fun smallModelOnLargeSourceStillTiles() = assertFalse(TilePolicy.singleTileEnough(1920, 1080, 480, 270, 2))
	@Test fun exactMatchIsOneTile() = assertTrue(TilePolicy.singleTileEnough(1280, 720, 1280, 720, 2))
}
