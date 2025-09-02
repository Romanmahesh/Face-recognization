import cv2 as cv
#reading images
img=cv.imread(r"facedetaction_project\img\1.png")
#show image
# [ cv.imshow("image",img) ] --
#grayscaling the image or changing to any color you want
# gray=cv.cvtColor(img,cv.COLOR_BGR2RGBA)
#resize
resized=cv.resize(img,(1000,1000))

#rectange:(top left and top right corrdiaate)
 #200 200 is x1y1 400 400 is x2y2 and next is color for ravtange and 4 is width of rectange
cv.rectangle(resized,(200,200),(400,400),(0,255,0),6) 

#Edge detcation using canny;canny is the pretrained ML model to detact edge
#canny
# edges=cv.Canny(resized,threshold1=500,threshold2=600)#to find 
# flipped=cv.flip(resized,-1) #1 -1 value for  horizentaly or vertically flipping the 

cv.imshow("image",resized)  
#time to wait the 
cv.waitKey(0) 










