import cv2 as cv
#read the image
image = cv.imread(r"facedetaction_project\img\d.png")
#convert
gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

#haar cascade 
face_cascade=cv.CascadeClassifier(cv.data.haarcascades+ "haarcascade_frontalface_default.xml")  #loading trained model
#scale factor:zoom by how much rate(and check face detaction) 1.1 is 10 percentege 1.2 is
# 20 and goes on and the less scale the more accurate
# #minNeighbour:5= if 5 rectange overlap in face the face is dectected and maximum area coverved area is collected 

faces=face_cascade.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5) #its return tuples ((x,y,w,h))
for (x,y,w,h) in faces:
    cv.rectangle(image,(x,y),(x+w,y+h),(0,255,0),3)
    
cv.imshow("faces",image)
cv.waitKey(0)



